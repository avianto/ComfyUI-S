static inline void rotate(float *restrict x) {
    for (int step=1; step<=64; step*=4) {
        for (int off=0; off<256; off+=4*step) {
            for (int j=off; j<off+step; ++j) {
                float a=x[j], b=x[j+step], c=x[j+2*step], d=x[j+3*step];
                x[j]        = (a+b)+(c-d);
                x[j+step]   = (a+b)-(c-d);
                x[j+2*step] = (a-b)+(c+d);
                x[j+3*step] = (c+d)-(a-b);
            }
        }
    }
}
