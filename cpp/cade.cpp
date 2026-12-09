// Packed CADE: lossless 2-bit previous Pool plus three 32-bit
// event bitplanes (changed, sign, magnitude2). C is 16 or 32 channels.
// Precompute Whalf=W/2
// *once per checkpoint*, shared across all packets, no event multiplies.
// Arithmetic implementation; no hardware latency or energy estimate.
#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>

extern "C" int cade_packed_ternary_output_owned_f32(
  const float*cur,const float*W,const float*Whalf,float*cache,
  uint32_t*old_pool_2bit,int B,int C,int O,int L,uint64_t*count){
  if(!cur||!W||!Whalf||!cache||!old_pool_2bit||!count||B<1||C<1||C>32||O<1||O>32||L<1)return -1;
  const int words=(2*C+31)/32; // C16 ->1 word; C32 ->2 words
  const size_t n=(size_t)B*L;
  std::vector<uint32_t> changed(n,0u),negative(n,0u),mag2(n,0u);
  uint64_t eventcount=0, outcells=0;
  for(int b=0;b<B;++b){
    for(int j=0;j<L;++j){
      uint32_t bits=0,negs=0,twos=0;
      uint32_t newPacked[2]={0,0};
      const size_t base=((size_t)b*L+j)*words;
      // Load each packed historical word once for this spatial site.
      // Previous pooled values are reused from a packed register word.
      uint32_t oldPacked[2]={0,0};
      for(int w=0;w<words;++w)oldPacked[w]=old_pool_2bit[base+w];
      for(int c=0;c<C;++c){
        const float v=cur[((size_t)b*C+c)*L+j];
        const int now=(v==0.f?0:v==0.5f?1:v==1.f?2:-1);
        if(now<0)return -2; // generated from AvgPool of binary spikes ONLY
        const int wi=(2*c)/32, bit=(2*c)%32;
        const int old=(oldPacked[wi]>>bit)&3;
        if(old>2)return -3;
        newPacked[wi]|=uint32_t(now)<<bit;
        const int delta=now-old;
        if(delta){
          bits|=uint32_t(1)<<c;
          if(delta<0)negs|=uint32_t(1)<<c;
          if(delta==2||delta==-2)twos|=uint32_t(1)<<c;
          ++eventcount;
        }
      }
      for(int w=0;w<words;++w)old_pool_2bit[base+w]=newPacked[w];
      changed[(size_t)b*L+j]=bits;
      negative[(size_t)b*L+j]=negs;
      mag2[(size_t)b*L+j]=twos;
    }
  }
  for(int b=0;b<B;++b){
    for(int p=0;p<L;++p){
      uint32_t neighbors[3]={},un=0;
      for(int k=0;k<3;++k){
        const int j=p+k-1;
        if(j>=0&&j<L){neighbors[k]=changed[(size_t)b*L+j];un|=neighbors[k];}
      }
      if(!un)continue;
      float acc[32]={};
      for(int k=0;k<3;++k){
        const int j=p+k-1;
        if(j<0||j>=L)continue;
        uint32_t mm=neighbors[k];
        const uint32_t ns=negative[(size_t)b*L+j];
        const uint32_t tw=mag2[(size_t)b*L+j];
        while(mm){
          const int c=__builtin_ctz(mm);
          const uint32_t m=uint32_t(1)<<c;
          for(int o=0;o<O;++o){
            const size_t wi=((size_t)o*C+c)*3+k;
            const float v=(tw&m)?W[wi]:Whalf[wi];
            if(ns&m)acc[o]-=v;else acc[o]+=v;
          }
          mm&=mm-1;
        }
      }
      for(int o=0;o<O;++o){
        const size_t addr=((size_t)b*O+o)*L+p;
        cache[addr]+=acc[o];++outcells;
      }
    }
  }
  count[0]=eventcount;
  count[1]=outcells;
  count[2]=n*(uint64_t)C; // 2bit code comparisons
  count[3]=n*(uint64_t)words; // packed oldpool read words
  count[4]=n*(uint64_t)words; // packed oldpool written words
  count[5]=n*3; // event mask writes: changed, sign, mag2
  return 0;
}

// Matched activation-sparse reference: the same
// pooled ternary P in {0,0.5,1}, encoded as (is_nonzero,is_one) per position.
// Same precomputed W_half as Delta version, no event multiplies. No history.
extern "C" int cade_packed_activation_output_owned_f32(
  const float*cur,const float*W,const float*Whalf,float*out,
  int B,int C,int O,int L,uint64_t*count){
  if(!cur||!W||!Whalf||!out||!count||B<1||C<1||C>32||O<1||O>32||L<1)return -1;
  const size_t n=(size_t)B*L;
  std::vector<uint32_t> nonzero(n,0u),isone(n,0u);
  uint64_t ev=0;
  for(int b=0;b<B;++b)for(int j=0;j<L;++j){
    uint32_t nz=0,one=0;
    for(int c=0;c<C;++c){
      const float v=cur[((size_t)b*C+c)*L+j];
      if(v!=0.f&&v!=0.5f&&v!=1.f)return -2;
      if(v!=0.f){nz|=1u<<c;++ev;}
      if(v==1.f)one|=1u<<c;
    }
    nonzero[(size_t)b*L+j]=nz;
    isone[(size_t)b*L+j]=one;
  }
  for(int b=0;b<B;++b)for(int p=0;p<L;++p){
    uint32_t m[3]={};
    for(int k=0;k<3;++k){const int j=p+k-1;if(j>=0&&j<L)m[k]=nonzero[(size_t)b*L+j];}
    float acc[32]={};
    for(int k=0;k<3;++k){
      const int j=p+k-1;
      if(j<0||j>=L)continue;
      uint32_t x=m[k];
      const uint32_t full=isone[(size_t)b*L+j];
      while(x){
        const int c=__builtin_ctz(x);const uint32_t bit=1u<<c;
        for(int o=0;o<O;++o){
          const size_t widx=((size_t)o*C+c)*3+k;
          acc[o]+=((full&bit)?W[widx]:Whalf[widx]);
        }
        x&=x-1;
      }
    }
    for(int o=0;o<O;++o)out[((size_t)b*O+o)*L+p]=acc[o];
  }
  count[0]=ev;count[1]=n*(uint64_t)C;
  return 0;
}
