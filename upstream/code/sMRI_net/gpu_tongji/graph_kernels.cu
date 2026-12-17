// Exact undirected bitset kernels. No graph/node/edge/source sampling.
extern "C" {

__global__ void bytes_to_words(const unsigned char* input, unsigned int* output,
                              int rows, int n, int row_bytes, int words) {
    long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    long long total=(long long)rows*words;
    if(index>=total) return;
    int row=(int)(index/words),word=(int)(index%words);
    unsigned int value=0;
    for(int b=0;b<4;b++) {
        int byte=word*4+b;
        if(byte<row_bytes) value|=((unsigned int)input[(long long)row*row_bytes+byte])<<(24-8*b);
    }
    value=__brev(value);
    if(word==words-1 && (n&31)) value&=(1u<<(n&31))-1u;
    output[index]=value;
}

__global__ void words_to_bytes(const unsigned int* input, unsigned char* output,
                              int rows, int row_bytes, int words) {
    long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(long long)rows*row_bytes) return;
    int row=(int)(index/row_bytes),byte=(int)(index%row_bytes);
    unsigned int value=__brev(input[(long long)row*words+byte/4]);
    output[index]=(unsigned char)((value>>(24-8*(byte&3)))&255u);
}

__global__ void degrees(const unsigned int* a, unsigned long long* result,
                        int n, int words) {
    int node=blockIdx.x;
    __shared__ unsigned int counts[256];
    unsigned int value=0;
    for(int w=threadIdx.x;w<words;w+=blockDim.x) value+=__popc(a[(long long)node*words+w]);
    counts[threadIdx.x]=value;
    __syncthreads();
    for(int stride=blockDim.x/2;stride;stride/=2) {
        if(threadIdx.x<stride) counts[threadIdx.x]+=counts[threadIdx.x+stride];
        __syncthreads();
    }
    if(threadIdx.x==0 && node<n) result[node]=(unsigned long long)counts[0];
}

__global__ void closed_triplets(const unsigned int* a, unsigned long long* result,
                               int n, int words, int start, int stop) {
    int node=start+blockIdx.x;
    if(node>=stop) return;
    int lane=threadIdx.x&31,warp=threadIdx.x/32,warps=blockDim.x/32;
    __shared__ unsigned long long sums[32];
    unsigned long long local=0;
    for(int j=warp;j<n;j+=warps) {
        if((a[(long long)node*words+j/32]>>(j&31))&1u) {
            unsigned long long common=0;
            for(int w=lane;w<words;w+=32)
                common+=(unsigned long long)__popc(a[(long long)node*words+w]&a[(long long)j*words+w]);
            for(int offset=16;offset;offset/=2)
                common+=__shfl_down_sync(0xffffffffu,common,offset);
            if(lane==0) local+=common;
        }
    }
    if(lane==0) sums[warp]=local;
    __syncthreads();
    if(threadIdx.x==0) {
        unsigned long long total=0;
        for(int w=0;w<warps;w++) total+=sums[w];
        result[node]=total; // sum over all neighbors = twice the node triangle count.
    }
}

__global__ void initialize_bfs(unsigned int* visited, unsigned int* frontier,
                               int count, int words, int first_source) {
    int source=blockIdx.x*blockDim.x+threadIdx.x;
    if(source>=count) return;
    int node=first_source+source;
    unsigned int bit=1u<<(node&31);
    visited[(long long)source*words+node/32]=bit;
    frontier[(long long)source*words+node/32]=bit;
}

__global__ void expand_bfs(const unsigned int* a, const unsigned int* visited,
                           const unsigned int* frontier, unsigned int* next,
                           const unsigned int* prior_counts, int n, int words) {
    int word=blockIdx.x*blockDim.x+threadIdx.x,source=blockIdx.y;
    if(word>=words) return;
    long long index=(long long)source*words+word;
    if(prior_counts[source]==0) { next[index]=0; return; }
    unsigned int valid=0xffffffffu;
    if(word==words-1 && (n&31)) valid=(1u<<(n&31))-1u;
    unsigned int remaining=(~visited[index])&valid;
    if(!remaining) { next[index]=0; return; }
    unsigned int merged=0;
    bool covered=false;
    for(int fw=0;fw<words && !covered;fw++) {
        unsigned int active=frontier[(long long)source*words+fw];
        while(active) {
            int bit=__ffs((int)active)-1,node=fw*32+bit;
            merged|=a[(long long)node*words+word];
            if((merged&remaining)==remaining) { covered=true; break; }
            active&=active-1u;
        }
    }
    next[index]=merged&remaining;
}

__global__ void commit_bfs(unsigned int* visited, unsigned int* frontier,
                           const unsigned int* next, unsigned long long* reached,
                           unsigned long long* distance_sum, double* inverse_sum,
                           unsigned int* new_counts, int words, int level) {
    int source=blockIdx.x;
    __shared__ unsigned int counts[256];
    unsigned int count=0;
    for(int word=threadIdx.x;word<words;word+=blockDim.x) {
        long long index=(long long)source*words+word;
        unsigned int hits=next[index];
        frontier[index]=hits;
        visited[index]|=hits;
        count+=__popc(hits);
    }
    counts[threadIdx.x]=count;
    __syncthreads();
    for(int stride=blockDim.x/2;stride;stride/=2) {
        if(threadIdx.x<stride) counts[threadIdx.x]+=counts[threadIdx.x+stride];
        __syncthreads();
    }
    if(threadIdx.x==0) {
        unsigned int found=counts[0];
        new_counts[source]=found;
        reached[source]+=(unsigned long long)found;
        distance_sum[source]+=(unsigned long long)level*found;
        inverse_sum[source]+=(double)found/(double)level;
    }
}

__global__ void component_representative(const unsigned int* visited, int* result,
                                         int n, int words) {
    int source=blockIdx.x;
    __shared__ int minimum[256];
    int value=n;
    for(int w=threadIdx.x;w<words;w+=blockDim.x) {
        unsigned int bits=visited[(long long)source*words+w];
        if(bits) { int node=w*32+__ffs((int)bits)-1; value=node<value?node:value; }
    }
    minimum[threadIdx.x]=value;
    __syncthreads();
    for(int stride=blockDim.x/2;stride;stride/=2) {
        if(threadIdx.x<stride) {
            int other=minimum[threadIdx.x+stride];
            minimum[threadIdx.x]=other<minimum[threadIdx.x]?other:minimum[threadIdx.x];
        }
        __syncthreads();
    }
    if(threadIdx.x==0) result[source]=minimum[0];
}

__device__ __forceinline__ void select_bit(unsigned int* a, int n, int words,
                                            int i,int j,double value,double cutoff,
                                            int tie_i,int tie_j,int has_ties) {
    if(j<=i) return;
    bool choose=value>cutoff;
    if(has_ties && value==cutoff && (i<tie_i || (i==tie_i && j<=tie_j))) choose=true;
    if(choose) {
        atomicOr(a+(long long)i*words+j/32,1u<<(j&31));
        atomicOr(a+(long long)j*words+i/32,1u<<(i&31));
    }
}

__global__ void select_upper_f32(const float* weights,unsigned int* a,int n,int words,
                                 int first,int rows,double cutoff,int tie_i,int tie_j,int has_ties) {
    long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(long long)rows*n) return;
    int i=first+(int)(index/n),j=(int)(index%n);
    select_bit(a,n,words,i,j,(double)weights[index],cutoff,tie_i,tie_j,has_ties);
}

__global__ void select_upper_f64(const double* weights,unsigned int* a,int n,int words,
                                 int first,int rows,double cutoff,int tie_i,int tie_j,int has_ties) {
    long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(long long)rows*n) return;
    int i=first+(int)(index/n),j=(int)(index%n);
    select_bit(a,n,words,i,j,weights[index],cutoff,tie_i,tie_j,has_ties);
}

__global__ void validate_graph(const unsigned int* a,int n,int words,unsigned int* error) {
    long long index=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=(long long)n*n) return;
    int i=(int)(index/n),j=(int)(index%n);
    unsigned int x=(a[(long long)i*words+j/32]>>(j&31))&1u;
    unsigned int y=(a[(long long)j*words+i/32]>>(i&31))&1u;
    if(x!=y || (i==j && x)) atomicOr(error,1u);
}
}
