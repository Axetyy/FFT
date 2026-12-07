import numpy as np

def cooley_tukey_ifft(z):
    """
    Inverse Discrete Fourier Transform using the Cooley-Tukey IFFT algorithm.
    """
    n = len(z)
    if n <= 1:
        return z
    even = cooley_tukey_ifft(z[0::2])
    odd = cooley_tukey_ifft(z[1::2])
    #  for k = 0 to (N/2)-1 do                      combine DFTs of two halves:
    #     p ← Xk
    #     q ← exp(−2πi/N k) Xk+N/2
    #     Xk ← p + q 
    #     Xk+N/2 ← p − q
    # end for
    for k in range(n // 2):
        t = np.exp(2j*np.pi*k/n) * odd[k]
        z[k] = even[k] + t
        z[k + n//2] = even[k] - t
    return z
    
