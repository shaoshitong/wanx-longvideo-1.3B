#include <torch/types.h>
#include <cuda_runtime.h>
#include <cuda.h>


unsigned int cdiv(unsigned int a, unsigned int b)
{
  return (a + b - 1) / b;
}

__global__ void flash_attn_kernel( // Q,K,V: [bs, n_head, N_inp, d]
    float *Q, float *K, float *V, float *O, float *L, float *M,  // Q: Query, K: Key, V: Value, O: Output, L: Log-sum-exp, M: Mask
    const int N_inp, const int N_out, const int d, // N_inp: Number of input tokens, N_out: Number of output tokens, d: Dimension of the token embeddings
    const int T_c, const int T_r, const int B_c, const int B_r,
    const float scale_factor)
{
    int tx = threadIdx.x;
    int bx = blockIdx.x; int by = blockIdx.y;

    int qkv_offset = bx * gridDim.y * N_inp * d + by * N_inp * d; //一个block执行一个token的计算
    int lm_offset = int(qkv_offset / d); // L,M: [bs, n_head, N_out, 1]

    extern __shared__ float shared_memory[]; // [B_c * d * 3 + B_r * B_c]
    float *Qi = shared_memory;
    float *Ki = &shared_memory[B_c * d];
    float *Vi = &shared_memory[B_c * d * 2];
    float *Si = &shared_memory[B_c * d * 3];

    // Do flash attention for one token
    for (int t_tile = 0; t_tile < N_inp; t_tile += B_c)
    {
        for (int latest_tile = 0; latest_tile < d; latest_tile += 1)
        {
            Ki[(tx * d) + latest_tile] = K[qkv_offset + t_tile * d + tx * d + latest_tile]; // ty?
            Vi[(tx * d) + latest_tile] = V[qkv_offset + t_tile * d + tx * d + latest_tile]; // ty?
        }
        __syncthreads();

        for (int t_tile2 = 0; t_tile2 < N_out; t_tile2 += B_r)
        { 
            for (int latest_tile = 0; latest_tile < d; latest_tile += 1)
            {
                Qi[tx * d + latest_tile] = Q[qkv_offset + t_tile2 * d + tx * d + latest_tile];
            }
            // __syncthreads();

            float row_m_prev = M[lm_offset + t_tile2 + tx];
            float row_l_prev = L[lm_offset + t_tile2 + tx];
            float row_m_cur = -INFINITY;

            for (int t_tile3 = 0; t_tile3 < B_c; t_tile3 += 1)
            {
                float sum = 0;
                for (int latest_tile = 0; latest_tile < d; latest_tile += 1) sum += Qi[tx * d + latest_tile] * Ki[t_tile3 * d + latest_tile];
                
                // if (tx == 0) printf("sum[%d,%d] = %f\n", t_tile3, tx, sum);
                // __syncthreads();
                sum *= scale_factor;
                // if (tx == 0) printf("sum[%d,%d] = %f\n", t_tile3, tx, sum);
                // __syncthreads();
                Si[tx * B_c + t_tile3] = sum;
                if (sum > row_m_cur) row_m_cur = sum;
            }
            float row_l_cur = 0.0f;
            float row_m_new = max(row_m_prev, row_m_cur);
            for(int t_tile3 = 0; t_tile3 < B_c; t_tile3 += 1)
            {
                // if (tx == 0) printf("Si[%d] = %f, %f\n", tx * B_c + t_tile3, Si[tx * B_c + t_tile3], row_m_cur);
                // __syncthreads();
                Si[tx * B_c + t_tile3] = __expf(Si[tx * B_c + t_tile3] - row_m_new);
                row_l_cur += Si[tx * B_c + t_tile3];
            }
            float row_l_new = (row_l_prev * __expf(row_m_prev - row_m_new)) + row_l_cur; // * __expf(row_m_cur - row_m_new);

            for (int latest_tile = 0; latest_tile < d; latest_tile += 1)
            {
                float pv =  0.0f;
                // for (int t_tile3 = 0; t_tile3 < B_c; t_tile3 += 1) printf("Si[%d] = %f, ", tx * B_c + t_tile3, Si[tx * B_c + t_tile3]);
                // printf("\n");
                // __syncthreads();
                for (int t_tile3 = 0; t_tile3 < B_c; t_tile3 += 1) pv += Si[tx * B_c + t_tile3] * Vi[t_tile3 * d + latest_tile];

                // printf("T[%d] = %f, %f\n", tx, __expf(row_m_cur - row_m_new) * pv, pv);
                // __syncthreads();
                O[qkv_offset + t_tile2 * d + tx * d + latest_tile] = \
                 (1 / row_l_new) * ((row_l_prev * __expf(row_m_prev - row_m_new) * O[qkv_offset + t_tile2 * d + tx * d + latest_tile]) + \
                 (pv));
                //  printf("O[%d] = %f\n", qkv_offset + t_tile2 * d + tx * d + latest_tile, O[qkv_offset + t_tile2 * d + tx * d + latest_tile]);
                // __syncthreads();
            }

            M[lm_offset + t_tile2 + tx] = row_m_new;
            L[lm_offset + t_tile2 + tx] = row_l_new;
        }
        
        __syncthreads();
    }

}

torch::Tensor flash_attn(
   torch::Tensor Q, torch::Tensor K, torch::Tensor V
)
{
    // TODO: determine Bc, Br dynamically
    const int Bc = 32; const int Br = 32;

    const int B = Q.size(0); const int nh = Q.size(1); const int d = Q.size(3);
    const int N_inp = K.size(2); const int N_out = Q.size(2);
    const float scale_factor  = 1.0f / sqrt(d);
    const int T_c = cdiv(N_inp, Bc);
    const int T_r = cdiv(N_out, Br);

    // Initialize O, l, m to HBM
    auto O = torch::zeros_like(Q);
    auto l = torch::zeros({B, nh, N_out});
    auto m = torch::full({B, nh, N_out}, -INFINITY);
    torch::Device device(torch::kCUDA);
    l = l.to(device); m = m.to(device);
    const int sram_size = (3 * Bc * d * sizeof(float)) + (Bc * Br * sizeof(float));
    int max_sram_size;
    cudaDeviceGetAttribute(&max_sram_size, cudaDevAttrMaxSharedMemoryPerBlock, 0);
    printf("Max shared memory: %d, requested shared memory: %d \\n", max_sram_size, sram_size);
    dim3 grid_dim(B, nh);  // batch_size x num_heads
    dim3 block_dim(Bc);  // Bc threads per block

    flash_attn_kernel<<<grid_dim, block_dim, sram_size>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(),
        O.data_ptr<float>(), l.data_ptr<float>(), m.data_ptr<float>(),
        N_inp, N_out, d, T_c, T_r, Bc, Br, scale_factor
    );
    return O;
}