/* Original integration fixture: no third-party sources or datasets bundled. */
#include <stdio.h>
#include <stddef.h>
#include <gsl/gsl_ntuple.h>
#include <gsl/gsl_version.h>

#ifdef PACK_ROWS
#pragma pack(push,1)
#endif
struct Observation { unsigned char sensor; double level; short status; };
#ifdef PACK_ROWS
#pragma pack(pop)
#endif

int main(int argc, char **argv) {
    if(argc!=2) return 1;
    struct Observation x={0};
    gsl_ntuple *t=gsl_ntuple_create(argv[1],&x,sizeof x);
    if(!t) return 2;
    for (unsigned i=0;i<2048;i++) {
        x.sensor=i%13; x.level=(double)((int)(i%43)-21)/4.; x.status=i%5-2;
        if(gsl_ntuple_write(t)) return 3;
    }
    if(gsl_ntuple_close(t)) return 4;
    t=gsl_ntuple_open(argv[1],&x,sizeof x);
    if(!t) return 5;
    int n=0, selected=0; double total=0;
    while(gsl_ntuple_read(t)==0){
        n++;
        if(x.status>0 && x.sensor==3){selected++; total+=x.level;}
    }
    if(gsl_ntuple_close(t)) return 6;
    printf("%s %d %d %g %zu\n",gsl_version,n,selected,total,sizeof x);
    return n!=2048;
}
