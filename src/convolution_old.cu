#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <cstdlib>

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
__global__ void gpuConv(const unsigned char* in,unsigned char* out,int w,int h,int k){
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
int main(){
    const std::string inputPath="input/test_image.pgm";
    int w=0,h=0; std::vector<unsigned char> input;
    if(!readPGM(inputPath,w,h,input)){ std::cerr<<"Run prepare_image.py first.\n"; return 1; }
    std::cout<<"CUDA IMAGE CONVOLUTION - REAL PHOTO\nImage size: "<<w<<" x "<<h<<"\n";
    unsigned char *d_in=nullptr,*d_out=nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,input.size()));
    CUDA_CHECK(cudaMalloc(&d_out,input.size()));
    CUDA_CHECK(cudaMemcpy(d_in,input.data(),input.size(),cudaMemcpyHostToDevice));
    dim3 block(16,16),grid((w+15)/16,(h+15)/16);
    for(int k: {3,5,7}){
        std::vector<unsigned char> cpu,gpu(input.size());
        auto c0=std::chrono::high_resolution_clock::now();
        cpuConv(input,cpu,w,h,k);
        auto c1=std::chrono::high_resolution_clock::now();
        cudaEvent_t start,stop; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
        CUDA_CHECK(cudaEventRecord(start));
        gpuConv<<<grid,block>>>(d_in,d_out,w,h,k);
        CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop));
        float gpuMs=0; CUDA_CHECK(cudaEventElapsedTime(&gpuMs,start,stop));
        CUDA_CHECK(cudaMemcpy(gpu.data(),d_out,input.size(),cudaMemcpyDeviceToHost));
        auto cpuMs=std::chrono::duration<double,std::milli>(c1-c0).count();
        size_t mismatch=0; for(size_t i=0;i<cpu.size();i++) if(cpu[i]!=gpu[i]) mismatch++;
        std::string tag=std::to_string(k)+"x"+std::to_string(k);
        if(!writePGM("output/cpu_"+tag+".pgm",w,h,cpu)||!writePGM("output/gpu_"+tag+".pgm",w,h,gpu)){
            std::cerr<<"Could not write output. Check output folder.\n"; return 1;
        }
        std::cout<<"\nMask: "<<tag<<"\nCPU time: "<<cpuMs<<" ms\nCUDA kernel time: "<<gpuMs
                 <<" ms\nMismatch count: "<<mismatch<<"\nOutput matches CPU: "<<(mismatch==0?"YES":"NO")<<"\n";
        cudaEventDestroy(start);cudaEventDestroy(stop);
    }
    cudaFree(d_in);cudaFree(d_out);
    std::cout<<"\nEXPERIMENT COMPLETED! Images saved in output folder.\n";
    return 0;
}
