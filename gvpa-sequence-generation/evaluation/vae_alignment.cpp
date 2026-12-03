// Exact global NW metrics, deterministic diagonal > up > left tie-breaking.
// Optional acceleration only; same scoring as the frozen project evaluators.
#include <vector>
#include <algorithm>
extern "C" void gvpa_nw_many(const char* query, int nquery,
    const unsigned char* refs, const int* lengths, int count, int width,
    int match, int mismatch, int gap, double* result) {
    for(int r=0;r<count;++r){
        int n=lengths[r];
        std::vector<int> ps(n+1),pm(n+1,0),pp(n+1,0),cs(n+1),cm(n+1),cp(n+1);
        for(int j=0;j<=n;++j) ps[j]=j*gap;
        for(int i=1;i<=nquery;++i){
            cs[0]=i*gap; cm[0]=0; cp[0]=0;
            for(int j=1;j<=n;++j){
                bool eq=query[i-1]==refs[r*width+j-1];
                int diagonal=ps[j-1]+(eq?match:mismatch);
                int up=ps[j]+gap, left=cs[j-1]+gap;
                if(diagonal>=up && diagonal>=left){
                    cs[j]=diagonal; cm[j]=pm[j-1]+eq; cp[j]=pp[j-1]+1;
                }else if(up>=left){
                    cs[j]=up; cm[j]=pm[j]; cp[j]=pp[j];
                }else{
                    cs[j]=left; cm[j]=cm[j-1]; cp[j]=cp[j-1];
                }
            }
            ps.swap(cs); pm.swap(cm); pp.swap(cp);
        }
        result[r*4]=pp[n]?double(pm[n])/pp[n]:0.;
        result[r*4+1]=double(pp[n])/std::max(nquery,1);
        result[r*4+2]=double(pp[n])/std::max(n,1);
        result[r*4+3]=double(pm[n])/std::max(std::max(nquery,n),1);
    }
}
