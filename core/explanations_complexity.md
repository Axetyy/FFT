

### Speed of FFT convolution

For an image f (H×W) and kernel g (h×w), the full linear convolution is

\(out[r, c] = \sum_i \sum_j  f[r-i, c-j] · g[i, j]\)

Every output pixel is a weighted sum over the kernel footprint, and the output has size (H+h-1) × (W+w-1).

###  Direct cost

Each of the H·W image pixels gets multiplied by each of the h·w kernel entries, so the cost is about \(H·W·h·w\) multiply-adds. For square \(N×N\)and \(K×K\) this is \(O(N²K²)\). It grows quickly as the kernel grows.

### The convolution theorem

The Fourier transform turns convolution into pointwise multiplication:

\(FFT(f ∗ g) = FFT(f) · FFT(g)\)      (element-wise product)

So the algorithm is:

> Transform the image: F = FFT2(f)
Transform the kernel: G = FFT2(g)
Multiply pointwise: F · G, which is only M² multiplies
Inverse transform: out = IFFT2(F · G)

Multiplying two arrays element by element is cheap. All the cost is in the transforms, so everything depends on how fast the transform is.

### Where the FFT's speed comes from

####  Total FFT-convolution cost

Let M = N+K-1, padded up to P (the next power of two). We do three 2D transforms (two forward, one inverse) plus one pointwise multiply:

cost ≈ 3 · P² log₂P      →  O(P² log P)

K only enters through P. Compare with direct's O(N²K²).

### Worked numbers

Take a 1024×1024 image. Rough operation counts, counting a butterfly as about 10 flops and a multiply-add as 2 flops:

| Kernel | Direct (flops) |	FFT (flops) | Approx. gain | 
| --- | --- | ---| ---
| 3×3       | ~1.9·10⁷               | ~1.4·10⁹            | FFT is ~70x worse               |
| 64×64       | 	~8.6·10⁹               | 	~1.4·10⁹            | 	~6x               |
| 256×256       | 	~1.4·10¹¹               | 	~1.4·10⁹            | 	~100x               |

(P = 2048 in the last two rows, so the FFT cost is identical.)