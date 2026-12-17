// NVRTC-compatible: no dependency on host C math headers.
extern "C" {
__global__ void extra_word_counts(const unsigned int* a, unsigned int* counts, long long total) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i<total) counts[i]=__popc(a[i]);
}
__global__ void extra_csr(const unsigned int* a, const long long* prefix,
                          const long long* rowptr, int* cols, int n, int words) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(long long)n*words) return;
    int row=i/words,word=i%words;
    long long offset=rowptr[row]+(word?prefix[i-1]:0);
    unsigned int bits=a[i];
    while(bits) { int bit=__ffs((int)bits)-1;cols[offset++]=word*32+bit;bits&=bits-1u; }
}
__global__ void extra_neighbor_degree(const long long* rowptr,const int* cols,
                                     const unsigned long long* degree,double* result,int n) {
    int v=blockIdx.x;
    __shared__ unsigned long long sums[128];
    unsigned long long sum=0;
    for(long long p=rowptr[v]+threadIdx.x;p<rowptr[v+1];p+=blockDim.x) sum+=degree[cols[p]];
    sums[threadIdx.x]=sum;__syncthreads();
    for(int step=blockDim.x/2;step;step/=2) {if(threadIdx.x<step) sums[threadIdx.x]+=sums[threadIdx.x+step];__syncthreads();}
    if(threadIdx.x==0) result[v]=degree[v]?(double)sums[0]/(double)degree[v]:0.;
}
__global__ void brandes_init(int* distances,double* sigma,int n,int count,int start) {
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b<count) {distances[(long long)b*n+start+b]=0;sigma[(long long)b*n+start+b]=1.;}
}
// Pull predecessor path counts. Newly discovered vertices have level+1, so no
// write in this launch can change the level-valued predecessor set being read.
__global__ void brandes_forward(const long long* rowptr,const int* cols,
    int* distances,double* sigma,unsigned int* found,int* error,int n,int level) {
    int v=blockIdx.x,b=blockIdx.y;
    long long base=(long long)b*n;
    if(distances[base+v]!=-1) return;
    __shared__ double sums[128];
    double sum=0.;
    for(long long p=rowptr[v]+threadIdx.x;p<rowptr[v+1];p+=blockDim.x) {
        int u=cols[p];if(distances[base+u]==level) sum+=sigma[base+u];
    }
    sums[threadIdx.x]=sum;__syncthreads();
    for(int step=blockDim.x/2;step;step/=2) {if(threadIdx.x<step) sums[threadIdx.x]+=sums[threadIdx.x+step];__syncthreads();}
    if(threadIdx.x==0 && sums[0]>0.) {
        // An all-ones IEEE-754 exponent means infinity or NaN.
        // Preserve the nonfinite guard without requiring math.h/isfinite.
        unsigned long long bits=(unsigned long long)__double_as_longlong(sums[0]);
        if((bits & 0x7ff0000000000000ULL)==0x7ff0000000000000ULL) atomicExch(error,1);
        sigma[base+v]=sums[0];distances[base+v]=level+1;atomicAdd(found+b,1u);
    }
}
__global__ void brandes_reverse(const long long* rowptr,const int* cols,
    const int* distances,const double* sigma,double* dependency,int n,int level) {
    int v=blockIdx.x,b=blockIdx.y;long long base=(long long)b*n;
    if(distances[base+v]!=level) return;
    __shared__ double sums[128];double sum=0.;
    for(long long p=rowptr[v]+threadIdx.x;p<rowptr[v+1];p+=blockDim.x) {
        int w=cols[p];
        if(distances[base+w]==level+1)
            sum+=(sigma[base+v]/sigma[base+w])*(1.+dependency[base+w]);
    }
    sums[threadIdx.x]=sum;__syncthreads();
    for(int step=blockDim.x/2;step;step/=2) {if(threadIdx.x<step) sums[threadIdx.x]+=sums[threadIdx.x+step];__syncthreads();}
    if(threadIdx.x==0) dependency[base+v]=sums[0];
}
// Build the actual induced graph on a center's neighbors; paths must never
// traverse the removed center or any vertex outside this neighbor set.
__global__ void extra_induced(const unsigned int* graph,const int* neighbors,
    unsigned int* induced,int k,int words,int full_words) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=(long long)k*words) return;
    int row=i/words,word=i%words,u=neighbors[row];unsigned int bits=0;
    for(int bit=0;bit<32;bit++) {
        int j=word*32+bit;if(j>=k) break;
        int v=neighbors[j];
        if((graph[(long long)u*full_words+v/32]>>(v&31))&1u) bits|=1u<<bit;
    }
    induced[i]=bits;
}
}
