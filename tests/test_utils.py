from time import perf_counter
import jax.numpy as jnp

def compare_arrays(result,truth) -> jnp.float64:
    return jnp.amax(jnp.abs(result - truth))

def fun_testime(
    rfun,
    truth,
    efun=compare_arrays,
    ntest=10,
    tol=1e-10,
    **kwargs,
) -> bool:

    print('\n#############################################')
    print('testing ' + rfun.__name__)
    print('#############################################\n')

    err = 0
    for ii in range(ntest):
        start = perf_counter()
        result = rfun(**kwargs).block_until_ready()
        stop = perf_counter()
        err+= compare_arrays(result,truth)/ntest
        print(f'Time for iter {ii}: {stop - start:.6e}s')

    print(f'\naverage absolute error: {err:.6e}')
    return True if err<=tol else False
