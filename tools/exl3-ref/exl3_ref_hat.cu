// W_hat (rotated basis, fp16 [k][n]) of one EXL3 trellis decoded by exllamav3's own device code: dq_dispatch from
// exllamav3_ext/quant/exl3_dq.cuh (mul1 codebook, cb = 2; half_k = dq8_half), the 16x16 fragment order of
// reconstruct.cu's reconstruct_tile (lane l, value j -> row 2 (l % 4) + (j & 1) + 8 ((j >> 1) & 1), col l / 4 + 8 (j >> 2)).
// Test only, no torch: built against an exllamav3 checkout (v1.6.6 or later for the half-integer widths) by build.sh.
// usage: exl3_ref_hat <safetensors file> <trellis byte offset> <kt> <nt> <width code: K, or 15/25/35> <out file>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cuda_fp16.h>
#include "ptx.cuh"
#include "ev3_unions.cuh" // exllamav3 util.cuh unions, extracted by build.sh (util.cuh itself needs c10)
#include "quant/exl3_dq.cuh"

template <int K, bool HALF>
__global__ void hat_kernel(const uint32_t* __restrict__ tiles, uint16_t* __restrict__ out, int nt)
{
    constexpr int tw = HALF ? 4 * (2 * K + 1) : 8 * K;
    __shared__ uint32_t s[tw];
    const int tile = blockIdx.x, lane = threadIdx.x;
    for (int i = lane; i < tw; i += 32) s[i] = tiles[(size_t) tile * tw + i];
    __syncwarp();
    FragB f0, f1;
    dq_dispatch<K, 2, HALF>(s, lane * 8, f0, f1);
    half2 v[4] = { f0[0], f0[1], f1[0], f1[1] };
    const int kt = tile / nt, ntc = tile % nt, n = nt * 16;
    for (int q = 0; q < 4; ++q)
    {
        for (int h = 0; h < 2; ++h)
        {
            const int j = 2 * q + h;
            const int row = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
            const int col = (lane >> 2) + 8 * (j >> 2);
            const half x = h ? __high2half(v[q]) : __low2half(v[q]);
            out[(size_t) (kt * 16 + row) * n + ntc * 16 + col] = __half_as_ushort(x);
        }
    }
}

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(2); } } while (0)

int main(int argc, char** argv)
{
    if (argc != 7) { fprintf(stderr, "usage: exl3_ref_hat <file> <offset> <kt> <nt> <code> <out>\n"); return 1; }
    const long long off = atoll(argv[2]);
    const int kt = atoi(argv[3]), nt = atoi(argv[4]), code = atoi(argv[5]);
    const bool half_k = code >= 10;
    const int ka = half_k ? code / 10 : code;
    const int tw = half_k ? 4 * (2 * ka + 1) : 8 * ka;
    const size_t ntiles = (size_t) kt * nt, words = ntiles * tw;
    std::vector<uint32_t> h(words);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fseeko(f, off, SEEK_SET) != 0 || fread(h.data(), 4, words, f) != words) { fprintf(stderr, "read failed\n"); return 2; }
    fclose(f);
    uint32_t* d; uint16_t* o;
    CK(cudaMalloc(&d, words * 4));
    CK(cudaMalloc(&o, ntiles * 256 * 2));
    CK(cudaMemcpy(d, h.data(), words * 4, cudaMemcpyHostToDevice));
    const int g = (int) ntiles;
    switch (code)
    {
        case 1: hat_kernel<1, false><<<g, 32>>>(d, o, nt); break;
        case 2: hat_kernel<2, false><<<g, 32>>>(d, o, nt); break;
        case 3: hat_kernel<3, false><<<g, 32>>>(d, o, nt); break;
        case 4: hat_kernel<4, false><<<g, 32>>>(d, o, nt); break;
        case 5: hat_kernel<5, false><<<g, 32>>>(d, o, nt); break;
        case 6: hat_kernel<6, false><<<g, 32>>>(d, o, nt); break;
        case 8: hat_kernel<8, false><<<g, 32>>>(d, o, nt); break;
        case 15: hat_kernel<1, true><<<g, 32>>>(d, o, nt); break;
        case 25: hat_kernel<2, true><<<g, 32>>>(d, o, nt); break;
        case 35: hat_kernel<3, true><<<g, 32>>>(d, o, nt); break;
        default: fprintf(stderr, "code %d\n", code); return 1;
    }
    CK(cudaGetLastError());
    std::vector<uint16_t> r(ntiles * 256);
    CK(cudaMemcpy(r.data(), o, r.size() * 2, cudaMemcpyDeviceToHost));
    FILE* w = fopen(argv[6], "wb");
    if (!w || fwrite(r.data(), 2, r.size(), w) != r.size()) { fprintf(stderr, "write failed\n"); return 2; }
    fclose(w);
    return 0;
}
