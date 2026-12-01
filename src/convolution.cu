#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
 std::cerr<<"CUDA error: "<<cudaGetErrorString(e)<<" at line "<<__LINE__<<"\n"; return 1; } } while(0)

bool readPGM(const std::string& path, int& w, int& h, std::vector<unsigned char>& pixels) {
    std::ifstream f(path, std::ios::binary);
    if(!f){ std::cerr<<"Cannot open "<<path<<"\n"; return false; }
    std::string magic; f>>magic;
    if(magic!="P5" && magic!="P2"){ std::cerr<<"Input must be grayscale PGM (P5/P2).\n"; return false; }
    auto skipComments=[&](){
        while(f>>std::ws && f.peek()=='#'){ std::string line; std::getline(f,line); }
    };
    skipComments(); f>>w; skipComments(); f>>h; skipComments();
    int maxval; f>>maxval; f.get();
    if(w<=0||h<=0||maxval<=0||maxval>255){ std::cerr<<"Unsupported PGM dimensions/value.\n"; return false; }
    pixels.resize((size_t)w*h);
    if(magic=="P5"){
        f.read(reinterpret_cast<char*>(pixels.data()), pixels.size());
        if((size_t)f.gcount()!=pixels.size()){ std::cerr<<"PGM data is incomplete.\n"; return false; }
    } else {
        for(auto& p:pixels){ int v; if(!(f>>v)) return false; p=(unsigned char)v; }
    }
    return true;
}
bool writePGM(const std::string& path,int w,int h,const std::vector<unsigned char>& data){
    std::ofstream f(path,std::ios::binary);
    if(!f) return false;
    f<<"P5\n"<<w<<" "<<h<<"\n255\n";
    f.write(reinterpret_cast<const char*>(data.data()),data.size());
    return (bool)f;
}
void cpuConv(const std::vector<unsigned char>& in,std::vector<unsigned char>& out,int w,int h,int k){
    int r=k/2; out.assign((size_t)w*h,0);
    for(int y=0;y<h;y++) for(int x=0;x<w;x++){
        int sum=0,count=0;
        for(int dy=-r;dy<=r;dy++) for(int dx=-r;dx<=r;dx++){
            int xx=x+dx, yy=y+dy;
            if(xx>=0&&xx<w&&yy>=0&&yy<h){sum+=in[(size_t)yy*w+xx];count++;}
        }
        out[(size_t)y*w+x]=(unsigned char)(sum/count);
    }
}

// Original straightforward CUDA implementation (baseline).
__global__ void gpuConvBasic(const unsigned char* in,unsigned char* out,int w,int h,int k){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int r=k/2,sum=0,count=0;
    for(int dy=-r;dy<=r;dy++) for(int dx=-r;dx<=r;dx++){
        int xx=x+dx,yy=y+dy;
        if(xx>=0&&xx<w&&yy>=0&&yy<h){sum+=in[(size_t)yy*w+xx];count++;}
    }
    out[(size_t)y*w+x]=(unsigned char)(sum/count);
}

// Constant-memory mask. For this box/averaging filter all coefficients are 1.
__constant__ float c_mask[49];

__global__ void gpuConvConstant(const unsigned char* in,unsigned char* out,int w,int h,int k){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int r=k/2,sum=0,count=0;
    for(int dy=-r;dy<=r;dy++) for(int dx=-r;dx<=r;dx++){
        int xx=x+dx,yy=y+dy;
        float coeff=c_mask[(dy+r)*k+(dx+r)];
        if(xx>=0&&xx<w&&yy>=0&&yy<h){sum+=(int)(in[(size_t)yy*w+xx]*coeff);count++;}
    }
    out[(size_t)y*w+x]=(unsigned char)(sum/count);
}

// Shared-memory tiled kernel. Each block loads its tile plus halo into shared memory.
#define TILE 16
#define MAX_RADIUS 3
#define SHARED_W (TILE + 2*MAX_RADIUS)
__global__ void gpuConvShared(const unsigned char* in,unsigned char* out,int w,int h,int k){
    __shared__ unsigned char tile[SHARED_W][SHARED_W];
    int r=k/2;
    int tx=threadIdx.x,ty=threadIdx.y;
    int blockStartX=blockIdx.x*TILE;
    int blockStartY=blockIdx.y*TILE;

    // Threads cooperatively load the expanded tile (including halo).
    for(int index=ty*TILE+tx; index<SHARED_W*SHARED_W; index+=TILE*TILE){
        int sx=index%SHARED_W;
        int sy=index/SHARED_W;
        int gx=blockStartX+sx-MAX_RADIUS;
        int gy=blockStartY+sy-MAX_RADIUS;
        tile[sy][sx]=(gx>=0&&gx<w&&gy>=0&&gy<h)?in[(size_t)gy*w+gx]:0;
    }
    __syncthreads();

    int x=blockStartX+tx;
    int y=blockStartY+ty;
    if(x>=w||y>=h)return;
    int sum=0,count=0;
    for(int dy=-r;dy<=r;dy++) for(int dx=-r;dx<=r;dx++){
        int gx=x+dx,gy=y+dy;
        if(gx>=0&&gx<w&&gy>=0&&gy<h){
            sum+=tile[ty+MAX_RADIUS+dy][tx+MAX_RADIUS+dx];
            count++;
        }
    }
    out[(size_t)y*w+x]=(unsigned char)(sum/count);
}

int main(){
    const std::string inputPath="input/test_image.pgm";
    int w=0,h=0; std::vector<unsigned char> input;
    if(!readPGM(inputPath,w,h,input)){ std::cerr<<"Run prepare_image.py first.\n"; return 1; }
    std::cout<<"CUDA IMAGE CONVOLUTION - REAL PHOTO / OPTIMIZED\nImage size: "<<w<<" x "<<h<<"\n";
    unsigned char *d_in=nullptr,*d_out=nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,input.size()));
    CUDA_CHECK(cudaMalloc(&d_out,input.size()));
    CUDA_CHECK(cudaMemcpy(d_in,input.data(),input.size(),cudaMemcpyHostToDevice));
    dim3 block(TILE,TILE),grid((w+TILE-1)/TILE,(h+TILE-1)/TILE);

    for(int k: {3,5,7}){
        std::vector<unsigned char> cpu(input.size()), basic(input.size()), constant(input.size()), shared(input.size());
        auto c0=std::chrono::high_resolution_clock::now();
        cpuConv(input,cpu,w,h,k);
        auto c1=std::chrono::high_resolution_clock::now();
        double cpuMs=std::chrono::duration<double,std::milli>(c1-c0).count();

        float mask[49]={0};
        for(int i=0;i<k*k;i++) mask[i]=1.0f;
        CUDA_CHECK(cudaMemcpyToSymbol(c_mask,mask,sizeof(mask)));

        cudaEvent_t start,stop;
        CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
        auto runKernel=[&](int which, std::vector<unsigned char>& host)->float {
            cudaEventRecord(start);
            if(which==0) gpuConvBasic<<<grid,block>>>(d_in,d_out,w,h,k);
            else if(which==1) gpuConvConstant<<<grid,block>>>(d_in,d_out,w,h,k);
            else gpuConvShared<<<grid,block>>>(d_in,d_out,w,h,k);
            cudaError_t launchErr=cudaGetLastError();
            if(launchErr!=cudaSuccess){std::cerr<<"Kernel launch error: "<<cudaGetErrorString(launchErr)<<"\\n";return -1.0f;}
            cudaEventRecord(stop); cudaEventSynchronize(stop);
            float ms=0; cudaEventElapsedTime(&ms,start,stop);
            cudaMemcpy(host.data(),d_out,input.size(),cudaMemcpyDeviceToHost);
            return ms;
        };

        float basicMs=runKernel(0,basic);
        float constantMs=runKernel(1,constant);
        float sharedMs=runKernel(2,shared);


        auto check=[&](const std::vector<unsigned char>& result){
            size_t mismatch=0;for(size_t i=0;i<cpu.size();i++)if(cpu[i]!=result[i])mismatch++;
            return mismatch;
        };
        std::string tag=std::to_string(k)+"x"+std::to_string(k);
        if(!writePGM("output/cpu_"+tag+".pgm",w,h,cpu)||
           !writePGM("output/gpu_"+tag+".pgm",w,h,basic)||
           !writePGM("output/gpu_constant_"+tag+".pgm",w,h,constant)||
           !writePGM("output/gpu_shared_"+tag+".pgm",w,h,shared)){
            std::cerr<<"Could not write output. Check output folder.\n"; return 1;
        }

        std::cout<<"\nMask: "<<tag<<"\nCPU time: "<<cpuMs<<" ms"
                 <<"\nBasic CUDA time: "<<basicMs<<" ms | mismatch: "<<check(basic)
                 <<"\nConstant-memory CUDA time: "<<constantMs<<" ms | mismatch: "<<check(constant)
                 <<"\nShared-memory CUDA time: "<<sharedMs<<" ms | mismatch: "<<check(shared)
                 <<"\nSpeedup (basic): "<<cpuMs/basicMs<<"x"
                 <<"\nSpeedup (constant): "<<cpuMs/constantMs<<"x"
                 <<"\nSpeedup (shared): "<<cpuMs/sharedMs<<"x\n";
        cudaEventDestroy(start);cudaEventDestroy(stop);
    }
    cudaFree(d_in);cudaFree(d_out);
    std::cout<<"\nOPTIMIZATION EXPERIMENT COMPLETED! Images saved in output folder.\n";
    return 0;
}
