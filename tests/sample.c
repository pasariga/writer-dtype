/* Original fixture. No third-party writer source or field layouts are bundled. */
#include <stdio.h>
struct Triplet { signed short cell[2][3]; };
struct Reading { unsigned char station; unsigned long cycle; struct Triplet grid; double mean; };
static struct Reading vals[12];
int main(void) {
    for (int i=0;i<12;i++) {
        vals[i].station=1+i; vals[i].cycle=100000+i; vals[i].mean=(i+1)*0.25;
        for (int y=0;y<2;y++) for (int x=0;x<3;x++) vals[i].grid.cell[y][x]=-200+i*6+y*3+x;
    }
    return fwrite(vals,sizeof(vals[0]),12,stdout)!=12;
}
