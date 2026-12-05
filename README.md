# DS635 Project

## Study Objective

1. Map GPU execution techniques onto multicore CPUs, then benchmark them against a real GPU.
2. Analyze how Ollama runs LLMs on CPUs, both on its own and by splitting model layers between the CPU and GPU.

## GPU to CPU Mapping

| GPU    | CPU                                       |
| ------ | ----------------------------------------- |
| Grid   | All work items                            |
| Block  | Chunk (or a matrix tile)                  |
| Thread | Work item index                           |
| Warp   | Optional software grouping inside a chunk |

## Algorithms Through Visualizations

### Vector Addition

#### A

```
Input vectors A[N], B[N]
          |
          v
     Main CPU thread
          |
          v
   Iterate over elements
          |
          v
     Load A[i], B[i]
          |
          v
    Scalar addition
          |
          v
    Store C[i] directly
          |
          v
    Output vector C[N]
```

#### B

```
Input vectors A[N], B[N]
              |
              v
      Create 4 CPU workers
              |
              v
    Partition into contiguous ranges
              |
    +---------+---------+---------+
    |         |         |         |
    v         v         v         v
 Worker 0  Worker 1  Worker 2  Worker 3
 [0:25)    [25:50)   [50:75)   [75:100)
    |         |         |         |
    v         v         v         v
  Scalar    Scalar    Scalar    Scalar
 addition  addition  addition  addition
    |         |         |         |
    v         v         v         v
  Store     Store     Store     Store
   C[i]      C[i]      C[i]      C[i]
    |         |         |         |
    +---------+---------+---------+
              |
              v
       Join all workers
              |
              v
       Output vector C[N]
```

#### C

```
Input vectors A[N], B[N]
              |
              v
        Main CPU thread
              |
              v
    Compiler auto-vectorization
              |
              v
     Load 4 consecutive values

    A = [a0, a1, a2, a3]
    B = [b0, b1, b2, b3]
              |
              v
       SIMD vector addition

    +------+------+------+------+
    | a0+b0| a1+b1| a2+b2| a3+b3|
    +------+------+------+------+
              |
              v
       Store output vector
              |
              v
   Repeat + handle remaining elements
              |
              v
        Output vector C[N]
```

#### D

```
Input vectors A[N], B[N]
                   |
                   v
           Create 4 CPU workers
                   |
                   v
       Partition into contiguous ranges
                   |
    +--------------+--------------+--------------+
    |              |              |              |
    v              v              v              v
 Worker 0       Worker 1       Worker 2       Worker 3
 [0:25)         [25:50)        [50:75)        [75:100)
    |              |              |              |
    v              v              v              v
 Vector load    Vector load    Vector load    Vector load
    |              |              |              |
    v              v              v              v
 [0][1][2][3]  [0][1][2][3]  [0][1][2][3]  [0][1][2][3]
  SIMD lanes     SIMD lanes     SIMD lanes     SIMD lanes
    |              |              |              |
    v              v              v              v
 Vector add     Vector add     Vector add     Vector add
    |              |              |              |
    v              v              v              v
 Vector store   Vector store   Vector store   Vector store
    |              |              |              |
    v              v              v              v
 Scalar tail    Scalar tail    Scalar tail    Scalar tail
    |              |              |              |
    +--------------+--------------+--------------+
                   |
                   v
            Join all workers
                   |
                   v
            Output vector C[N]
```

#### E

```
Input vectors A[N], B[N]
                    |
                    v
            Grid of N work items
                    |
                    v
           Divide grid into chunks
                    |
                    v
             Scheduling policy
                    |
        +-----------+-----------+
        |                       |
        v                       v
   Static cyclic              Dynamic
  Chunk = Worker ID        Atomic counter
  Chunk += Workers        next_chunk++
        |                       |
        +-----------+-----------+
                    |
                    v
          Wake persistent worker pool
                    |
    +---------------+---------------+---------------+
    |               |               |               |
    v               v               v               v
 Worker 0        Worker 1        Worker 2        Worker 3
    |               |               |               |
    v               v               v               v
 Claim chunk     Claim chunk     Claim chunk     Claim chunk
    |               |               |               |
    v               v               v               v
 Scalar add      Scalar add      Scalar add      Scalar add
    |               |               |               |
    v               v               v               v
 Store C[i]      Store C[i]      Store C[i]      Store C[i]
    |               |               |               |
    v               v               v               v
 Next chunk      Next chunk      Next chunk      Next chunk
    |               |               |               |
    +---------------+---------------+---------------+
                    |
                    v
          Signal job completion
                    |
                    v
            Output vector C[N]

      Worker pool remains alive for next job
```

![](./images/va-e.png)

#### E_simd

```
Input vectors A[N], B[N]
                    |
                    v
            Grid of N work items
                    |
                    v
           Divide grid into chunks
                    |
                    v
             Scheduling policy
                    |
        +-----------+-----------+
        |                       |
        v                       v
   Static cyclic              Dynamic
  Fixed assignment         Atomic counter
        |                       |
        +-----------+-----------+
                    |
                    v
          Wake persistent worker pool
                    |
    +---------------+---------------+---------------+
    |               |               |               |
    v               v               v               v
 Worker 0        Worker 1        Worker 2        Worker 3
    |               |               |               |
    v               v               v               v
 Claim chunk     Claim chunk     Claim chunk     Claim chunk
    |               |               |               |
    v               v               v               v
 Vector load     Vector load     Vector load     Vector load
    |               |               |               |
    v               v               v               v
 [0][1][2][3]   [0][1][2][3]   [0][1][2][3]   [0][1][2][3]
  SIMD lanes      SIMD lanes      SIMD lanes      SIMD lanes
    |               |               |               |
    v               v               v               v
 Vector add      Vector add      Vector add      Vector add
    |               |               |               |
    v               v               v               v
 Vector store    Vector store    Vector store    Vector store
    |               |               |               |
    v               v               v               v
 Handle tail     Handle tail     Handle tail     Handle tail
    |               |               |               |
    v               v               v               v
 Next chunk      Next chunk      Next chunk      Next chunk
    |               |               |               |
    +---------------+---------------+---------------+
                    |
                    v
           Signal job completion
                    |
                    v
            Output vector C[N]

      Worker pool remains alive for next job
```

#### F

```
Input vectors A[N], B[N]
                    |
                    v
             Metal buffers
                    |
                    v
             Command encoder
                    |
                    v
          Dispatch 1D thread grid
                    |
                    v
           Divide into threadgroups
                    |
     +--------------+--------------+
     |              |              |
     v              v              v
 Threadgroup 0  Threadgroup 1     ...
     |              |              |
     v              v              v
 Logical GPU     Logical GPU    Logical GPU
   threads         threads        threads
     |              |              |
     v              v              v
 Obtain global   Obtain global  Obtain global
    index i         index i        index i
     |              |              |
     +--------------+--------------+
                    |
                    v
             Boundary check
                    |
          +---------+---------+
          |                   |
        i < N               i >= N
          |                   |
          v                   v
    Load A[i], B[i]       Skip thread
          |
          v
    C[i] = A[i] + B[i]
          |
          v
      Store C[i]
          |
          +-------------------+
                    |
                    v
         Wait for GPU completion
                    |
                    v
            Output vector C[N]
```

![](./images/va-f.png)

### Matrix Multiplication

#### A

```
Input matrices A[N×N], B[N×N]
              |
              v
       Main CPU thread
              |
              v
       Select output row i
              |
              v
       Initialize C[i,:] = 0
              |
              v
       Iterate over k
              |
              v
       Load scalar A[i,k]
              |
              v
       Iterate over j
              |
              v
       Load scalar B[k,j]
              |
              v
       C[i,j] += A[i,k] × B[k,j]
              |
              v
       Repeat for all j, k, i
              |
              v
       Output matrix C[N×N]
```

#### B

```
Input matrices A[N×N], B[N×N]
                     |
                     v
             Create 4 CPU workers
                     |
                     v
          Partition output matrix rows
                     |
     +---------------+---------------+---------------+
     |               |               |               |
     v               v               v               v
  Worker 0        Worker 1        Worker 2        Worker 3
  Rows 0–31       Rows 32–63      Rows 64–95      Rows 96–127
     |               |               |               |
     v               v               v               v
 Initialize      Initialize      Initialize      Initialize
 output row      output row      output row      output row
     |               |               |               |
     v               v               v               v
  i → k → j       i → k → j       i → k → j       i → k → j
     |               |               |               |
     v               v               v               v
 Load A[i,k]     Load A[i,k]     Load A[i,k]     Load A[i,k]
 Load B[k,j]     Load B[k,j]     Load B[k,j]     Load B[k,j]
     |               |               |               |
     v               v               v               v
 Scalar MAC      Scalar MAC      Scalar MAC      Scalar MAC
     |               |               |               |
     v               v               v               v
 Update C        Update C        Update C        Update C
     |               |               |               |
     +---------------+---------------+---------------+
                     |
                     v
              Join all workers
                     |
                     v
              Output matrix C[N×N]
```

#### C

```
Input matrices A[N×N], B[N×N]
                   |
                   v
            Main CPU thread
                   |
                   v
           Select output row i
                   |
                   v
           Initialize C[i,:] = 0
                   |
                   v
           Iterate over k
                   |
                   v
           Load scalar A[i,k]
                   |
                   v
           Broadcast scalar A[i,k]

              [ a, a, a, a ]
                   |
                   v
       Load consecutive elements of B

           [ b0, b1, b2, b3 ]
                   |
                   v
       Load consecutive elements of C

           [ c0, c1, c2, c3 ]
                   |
                   v
          SIMD multiply-accumulate

    +--------+--------+--------+--------+
    | Lane 0 | Lane 1 | Lane 2 | Lane 3 |
    | c0+a×b0| c1+a×b1| c2+a×b2| c3+a×b3|
    +--------+--------+--------+--------+
                   |
                   v
           Store updated C values
                   |
                   v
           Repeat for all j, k, i
                   |
                   v
           Output matrix C[N×N]
```

#### D

```
Input matrices A[N×N], B[N×N]
                     |
                     v
             Create 4 CPU workers
                     |
                     v
          Partition output matrix rows
                     |
     +---------------+---------------+---------------+
     |               |               |               |
     v               v               v               v
  Worker 0        Worker 1        Worker 2        Worker 3
  Rows 0–31       Rows 32–63      Rows 64–95      Rows 96–127
     |               |               |               |
     v               v               v               v
 Initialize      Initialize      Initialize      Initialize
 output row      output row      output row      output row
     |               |               |               |
     v               v               v               v
 Load scalar A   Load scalar A   Load scalar A   Load scalar A
     |               |               |               |
     v               v               v               v
 Broadcast A     Broadcast A     Broadcast A     Broadcast A
     |               |               |               |
     v               v               v               v
 Load B and C    Load B and C    Load B and C    Load B and C
 vectors         vectors         vectors         vectors
     |               |               |               |
     v               v               v               v
 [0][1][2][3]    [0][1][2][3]    [0][1][2][3]    [0][1][2][3]
  SIMD lanes      SIMD lanes      SIMD lanes      SIMD lanes
     |               |               |               |
     v               v               v               v
  Vector MAC      Vector MAC      Vector MAC      Vector MAC
     |               |               |               |
     v               v               v               v
  Store C          Store C         Store C         Store C
     |               |               |               |
     v               v               v               v
 Repeat i,k,j    Repeat i,k,j    Repeat i,k,j    Repeat i,k,j
     |               |               |               |
     +---------------+---------------+---------------+
                     |
                     v
              Join all workers
                     |
                     v
              Output matrix C[N×N]
```

#### E

```
Input matrices A[128×128], B[128×128]
                      |
                      v
          Grid of 16,384 output elements
                      |
                      v
          Divide into 32×32 output tiles
                      |
                      v
                 16 tiles
                      |
                      v
             1 tile per chunk
                      |
                      v
              Scheduling policy
                      |
          +-----------+-----------+
          |                       |
          v                       v
     Static cyclic              Dynamic
     chunk = id             Atomic counter
     chunk += 4             next_chunk++
          |                       |
          +-----------+-----------+
                      |
                      v
           Wake persistent worker pool
                      |
      +---------------+---------------+---------------+
      |               |               |               |
      v               v               v               v
   Worker 0        Worker 1        Worker 2        Worker 3
      |               |               |               |
      v               v               v               v
   Get chunk       Get chunk       Get chunk       Get chunk
      |               |               |               |
      v               v               v               v
  Initialize      Initialize      Initialize      Initialize
  output tile     output tile     output tile     output tile
      |               |               |               |
      v               v               v               v
  Select k-block  Select k-block  Select k-block  Select k-block
      |               |               |               |
      v               v               v               v
   i → k → j       i → k → j       i → k → j       i → k → j
      |               |               |               |
      v               v               v               v
   Scalar MAC      Scalar MAC      Scalar MAC      Scalar MAC
      |               |               |               |
      v               v               v               v
   Update C        Update C        Update C        Update C
      |               |               |               |
      v               v               v               v
   Next chunk      Next chunk      Next chunk      Next chunk
      |               |               |               |
      +---------------+---------------+---------------+
                      |
                      v
             Signal job completion
                      |
                      v
             Output matrix C[128×128]

       Worker pool remains alive for next job
```

![](./images/e.png)

#### E_simd

```
Input matrices A[128×128], B[128×128]
                      |
                      v
          Grid of 16,384 output elements
                      |
                      v
          Divide into 32×32 output tiles
                      |
                      v
                 16 tiles
                      |
                      v
             1 tile per chunk
                      |
                      v
              Scheduling policy
                      |
          +-----------+-----------+
          |                       |
          v                       v
     Static cyclic              Dynamic
     Fixed assignment       Atomic counter
          |                       |
          +-----------+-----------+
                      |
                      v
           Wake persistent worker pool
                      |
      +---------------+---------------+---------------+
      |               |               |               |
      v               v               v               v
   Worker 0        Worker 1        Worker 2        Worker 3
      |               |               |               |
      v               v               v               v
   Get chunk       Get chunk       Get chunk       Get chunk
      |               |               |               |
      v               v               v               v
  Initialize      Initialize      Initialize      Initialize
  output tile     output tile     output tile     output tile
      |               |               |               |
      v               v               v               v
  Select k-block  Select k-block  Select k-block  Select k-block
      |               |               |               |
      v               v               v               v
  Broadcast A     Broadcast A     Broadcast A     Broadcast A
      |               |               |               |
      v               v               v               v
  Load B and C    Load B and C    Load B and C    Load B and C
  vectors         vectors         vectors         vectors
      |               |               |               |
      v               v               v               v
  [0][1][2][3]    [0][1][2][3]    [0][1][2][3]    [0][1][2][3]
   SIMD lanes      SIMD lanes      SIMD lanes      SIMD lanes
      |               |               |               |
      v               v               v               v
   Vector MAC      Vector MAC      Vector MAC      Vector MAC
      |               |               |               |
      v               v               v               v
   Update C        Update C        Update C        Update C
      |               |               |               |
      v               v               v               v
   Next chunk      Next chunk      Next chunk      Next chunk
      |               |               |               |
      +---------------+---------------+---------------+
                      |
                      v
             Signal job completion
                      |
                      v
             Output matrix C[128×128]

       Worker pool remains alive for next job
```

```
GPU Grid       -> 128×128 output matrix
GPU Block      -> 32×32 output tile
GPU Warp       -> SIMD execution group (analogy)
GPU Thread     -> Individual logical output element
GPU SIMT Lane  -> CPU SIMD lane (analogy)
GPU Scheduler  -> Static / dynamic chunk scheduling
```

![](./images/es.png)

#### E_2

```
Input matrices A[128×128], B[128×128]
                      |
                      v
          Grid of 16,384 output elements
                      |
                      v
          Divide into 64×64 output tiles
                      |
                      v
                   4 tiles
                      |
                      v
              1 tile per chunk
                      |
                      v
              Scheduling policy
                      |
          +-----------+-----------+
          |                       |
          v                       v
     Static cyclic              Dynamic
     Fixed assignment       Atomic counter
          |                       |
          +-----------+-----------+
                      |
                      v
           Wake persistent worker pool
                      |
      +---------------+---------------+---------------+
      |               |               |               |
      v               v               v               v
   Worker 0        Worker 1        Worker 2        Worker 3
    Tile 0          Tile 1          Tile 2          Tile 3
      |               |               |               |
      v               v               v               v
  Initialize      Initialize      Initialize      Initialize
  output tile     output tile     output tile     output tile
      |               |               |               |
      v               v               v               v
  Select k-block  Select k-block  Select k-block  Select k-block
      |               |               |               |
      v               v               v               v
   Packed A,B      Packed A,B      Packed A,B      Packed A,B
      |               |               |               |
      v               v               v               v
  Select 4×4      Select 4×4      Select 4×4      Select 4×4
  micro-tile      micro-tile      micro-tile      micro-tile
      |               |               |               |
      v               v               v               v
  Initialize      Initialize      Initialize      Initialize
  16 scalar       16 scalar       16 scalar       16 scalar
  accumulators    accumulators    accumulators    accumulators
      |               |               |               |
      v               v               v               v
  Outer-product   Outer-product   Outer-product   Outer-product
  accumulation    accumulation    accumulation    accumulation
      |               |               |               |
      v               v               v               v
  Complete all    Complete all    Complete all    Complete all
  k iterations    k iterations    k iterations    k iterations
      |               |               |               |
      v               v               v               v
  Write back      Write back      Write back      Write back
  4×4 block       4×4 block       4×4 block       4×4 block
      |               |               |               |
      v               v               v               v
  Next micro-tile Next micro-tile Next micro-tile Next micro-tile
      |               |               |               |
      +---------------+---------------+---------------+
                      |
                      v
             Signal job completion
                      |
                      v
             Output matrix C[128×128]
```

![](./images/e2.png)

#### E_simd_2

```
Input matrices A[128×128], B[128×128]
                      |
                      v
          Grid of 16,384 output elements
                      |
                      v
          Divide into 64×64 output tiles
                      |
                      v
                   4 tiles
                      |
                      v
              1 tile per chunk
                      |
                      v
              Scheduling policy
                      |
          +-----------+-----------+
          |                       |
          v                       v
     Static cyclic              Dynamic
     Fixed assignment       Atomic counter
          |                       |
          +-----------+-----------+
                      |
                      v
           Wake persistent worker pool
                      |
      +---------------+---------------+---------------+
      |               |               |               |
      v               v               v               v
   Worker 0        Worker 1        Worker 2        Worker 3
    Tile 0          Tile 1          Tile 2          Tile 3
      |               |               |               |
      v               v               v               v
  Initialize      Initialize      Initialize      Initialize
  output tile     output tile     output tile     output tile
      |               |               |               |
      v               v               v               v
  Select k-block  Select k-block  Select k-block  Select k-block
      |               |               |               |
      v               v               v               v
   Packed A,B      Packed A,B      Packed A,B      Packed A,B
      |               |               |               |
      v               v               v               v
  Select 4×16     Select 4×16     Select 4×16     Select 4×16
  micro-tile      micro-tile      micro-tile      micro-tile
      |               |               |               |
      v               v               v               v
  Initialize      Initialize      Initialize      Initialize
  16 vector       16 vector       16 vector       16 vector
  accumulators    accumulators    accumulators    accumulators
      |               |               |               |
      v               v               v               v
  Load 4 packed   Load 4 packed   Load 4 packed   Load 4 packed
  A scalars       A scalars       A scalars       A scalars
      |               |               |               |
      v               v               v               v
  Load 4 SIMD     Load 4 SIMD     Load 4 SIMD     Load 4 SIMD
  B vectors       B vectors       B vectors       B vectors
      |               |               |               |
      v               v               v               v
  Broadcast A     Broadcast A     Broadcast A     Broadcast A
      |               |               |               |
      v               v               v               v
  Vector MAC      Vector MAC      Vector MAC      Vector MAC
      |               |               |               |
      v               v               v               v
  Complete all    Complete all    Complete all    Complete all
  k iterations    k iterations    k iterations    k iterations
      |               |               |               |
      v               v               v               v
  Write back      Write back      Write back      Write back
  4×16 block      4×16 block      4×16 block      4×16 block
      |               |               |               |
      v               v               v               v
  Next micro-tile Next micro-tile Next micro-tile Next micro-tile
      |               |               |               |
      +---------------+---------------+---------------+
                      |
                      v
             Signal job completion
                      |
                      v
             Output matrix C[128×128]
```

```
GPU Grid             -> 128×128 output matrix
GPU Block            -> 64×64 output tile
GPU Warp             -> 4×16 software micro-kernel (analogy)
GPU Thread           -> Individual logical output element
GPU SIMT Lane        -> CPU SIMD lane (analogy)
GPU Shared Memory    -> Packed input buffers and cache reuse
GPU Private Register -> SIMD vector accumulator
GPU Scheduler        -> Static / dynamic chunk scheduling
```

![](./images/es2.png)

#### F

```
Input matrices A[128×128], B[128×128]
                      |
                      v
              Metal shared buffers
                      |
                      v
               Command encoder
                      |
                      v
          Grid of 128×128 logical threads
                      |
                      v
           64 threadgroups of 16×16
                      |
                      v
              GPU hardware scheduler
                      |
        +-------------+-------------+
        |             |             |
        v             v             v
   Threadgroup 0  Threadgroup 1    ...
   256 threads    256 threads
        |             |             |
        +-------------+-------------+
                      |
                      v
        Each thread owns one C[row,col]
                      |
                      v
           Initialize private sum = 0
                      |
                      v
              Select 16×16 k-block
                      |
                      v
          Cooperative loading of A, B
                      |
           +----------+----------+
           |                     |
           v                     v
   Threadgroup As         Threadgroup Bs
       [16×16]                [16×16]
           |                     |
           +----------+----------+
                      |
                      v
           Threadgroup barrier
                      |
                      v
          Each thread reads As and Bs
                      |
                      v
          Private multiply-accumulate

    sum += As[local_y,k] × Bs[k,local_x]

                      |
                      v
           Repeat for 16 local k values
                      |
                      v
           Threadgroup barrier
                      |
                      v
           Repeat for all 8 k-blocks
                      |
                      v
              Boundary check
                      |
           +----------+----------+
           |                     |
           v                     v
       Valid thread         Invalid thread
           |                     |
           v                     v
    Store private sum        Skip store
    C[row,col] = sum
           |                     |
           +----------+----------+
                      |
                      v
            Wait for GPU completion
                      |
                      v
             Output matrix C[128×128]
```

![](./images/f.png)

## How to Run

### Vector Addition

#### `A.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize A.cpp -o A

./A
```

#### `B.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize B.cpp -o B

./B
```

#### `B_pool.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize B_pool.cpp -o B_pool

./B_pool
```

#### `C.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize -Rpass=loop-vectorize C.cpp -o C

./C
```

#### `D.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize -Rpass=loop-vectorize D.cpp -o D

./D
```

#### `E.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize E.cpp -o E

./E
```

#### `E_simd.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize -Rpass=loop-vectorize E_simd.cpp -o E_simd

./E_simd
```

#### `F.mm`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -mmacosx-version-min=10.15 -fobjc-arc F.mm \
  -framework Foundation -framework Metal -o F

./F
```

#### `T.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize T.cpp -framework Accelerate -o T

./T
```

### Matrix Multiplication

#### `A.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize A.cpp -o A

./A
```

#### `B.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize B.cpp -o B

./B
```

#### `B_pool.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize B_pool.cpp -o B_pool

./B_pool
```

#### `C.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize -Rpass=loop-vectorize C.cpp -o C

./C
```

#### `D.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize -Rpass=loop-vectorize D.cpp -o D

./D
```

#### `E.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize E.cpp -o E

./E
```

#### `E_simd.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize -Rpass=loop-vectorize E_simd.cpp -o E_simd

./E_simd
```

#### `E_2.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fno-vectorize -fno-slp-vectorize E_2.cpp -o E_2

./E_2
```

#### `E_simd_2.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize -Rpass=loop-vectorize E_simd_2.cpp -o E_simd_2

./E_simd_2
```

#### `F.mm`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -mmacosx-version-min=10.15 -fobjc-arc F.mm \
  -framework Foundation -framework Metal -o F

./F
```

#### `T.cpp`

```bash
study_sdk="$(xcrun --sdk macosx --show-sdk-path)"

xcrun --sdk macosx clang++ -std=c++17 -O2 -stdlib=libc++ \
  -isysroot "$study_sdk" -isystem "$study_sdk/usr/include/c++/v1" \
  -ffp-contract=off -pthread -Wall -Wextra -pedantic \
  -fvectorize -fslp-vectorize T.cpp -framework Accelerate -o T

./T
```

## Results

All timings are reported in **milliseconds (ms)**; multiply by $10^{-3}$ to convert to seconds. For every variant, the 30 measured run times are summarized as:

| Statistic | Meaning |
|---|---|
| Minimum | fastest run |
| Median | middle run; the main result (robust to outliers) |
| Mean | average run |
| Maximum | slowest run |
| Std deviation | spread of the run times (sample, divides by count − 1) |
| Coefficient of variation (CV) | std deviation ÷ mean × 100 %; above ~5 % means a noisy measurement |

What limits speed: **vector addition is limited by memory**, **matrix multiplication by arithmetic**. Each problem therefore reports a different rate, computed from the median time (in ms):

| Problem | Rate | Formula | Unit |
|---|---|---|---|
| Vector addition | Throughput | $\dfrac{n}{\text{median} \times 1000}$ | million elements/s |
| Vector addition | Bandwidth | $\dfrac{12n}{\text{median} \times 10^{6}}$ | GB/s (12 bytes per element: read A, read B, write C) |
| Matrix multiplication | Effective GFLOP/s | $\dfrac{2n^{3}}{\text{median} \times 10^{6}}$ | useful arithmetic rate ($n^3$ multiplies + $n^3$ adds) |

### Vector Addition

#### A

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | 1 thread | 0.0040 | 30.3 | 2,526 |
| 100,000 | 1 thread | 0.039 | 30.9 | 2,575 |
| 1,000,000 | 1 thread | 0.405 | 29.6 | 2,469 |
| 10,000,000 | 1 thread | 3.90 | 30.8 | 2,564 |

#### B

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | 1 worker | 0.028 | 4.3 | 356 |
| 100,000 | 2 workers | 0.047 | 25.6 | 2,130 |
| 1,000,000 | 4 workers | 0.169 | 70.9 | 5,908 |
| 10,000,000 | 8 workers | 1.05 | 114.1 | 9,505 |

#### B_pool

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | 1 worker | 0.016 | 7.5 | 626 |
| 100,000 | 4 workers | 0.028 | 42.2 | 3,516 |
| 1,000,000 | 8 workers | 0.102 | 117.6 | 9,798 |
| 10,000,000 | 8 workers | 0.999 | 120.1 | 10,012 |

#### C

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | 1 thread | 0.0012 | 99.3 | 8,278 |
| 100,000 | 1 thread | 0.015 | 80.2 | 6,685 |
| 1,000,000 | 1 thread | 0.155 | 77.5 | 6,454 |
| 10,000,000 | 1 thread | 1.65 | 72.7 | 6,055 |

#### D

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | 1 worker | 0.030 | 3.9 | 328 |
| 100,000 | 2 workers | 0.033 | 36.1 | 3,009 |
| 1,000,000 | 4 workers | 0.129 | 92.9 | 7,744 |
| 10,000,000 | 8 workers | 1.07 | 112.1 | 9,342 |

#### E

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | 2 workers, chunk 4096, static | 0.0084 | 14.3 | 1,191 |
| 100,000 | 2 workers, chunk 16384, static | 0.026 | 46.2 | 3,849 |
| 1,000,000 | 8 workers, chunk 16384, dynamic | 0.119 | 100.8 | 8,402 |
| 10,000,000 | 8 workers, chunk 16384, dynamic | 1.04 | 115.0 | 9,584 |

#### E_simd

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | 1 worker, chunk 1024, static | 0.0068 | 17.6 | 1,463 |
| 100,000 | 2 workers, chunk 16384, dynamic | 0.017 | 69.7 | 5,811 |
| 1,000,000 | 8 workers, chunk 4096, static | 0.078 | 153.8 | 12,817 |
| 10,000,000 | 8 workers, chunk 16384, dynamic | 1.03 | 116.6 | 9,714 |

#### F kernel

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | GPU | 0.010 | 11.6 | 964 |
| 100,000 | GPU | 0.022 | 55.5 | 4,629 |
| 1,000,000 | GPU | 0.099 | 121.1 | 10,095 |
| 10,000,000 | GPU | 0.824 | 145.6 | 12,130 |

#### F resident

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | GPU | 0.202 | 0.6 | 50 |
| 100,000 | GPU | 0.249 | 4.8 | 402 |
| 1,000,000 | GPU | 0.319 | 37.6 | 3,131 |
| 10,000,000 | GPU | 1.42 | 84.5 | 7,043 |

#### F end-to-end

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | GPU | 0.235 | 0.5 | 43 |
| 100,000 | GPU | 0.271 | 4.4 | 369 |
| 1,000,000 | GPU | 0.559 | 21.5 | 1,788 |
| 10,000,000 | GPU | 4.12 | 29.2 | 2,429 |

#### Tuned

| n | Best setting | Median (ms) | Bandwidth (GB/s) | Throughput (M elem/s) |
|---|---|---:|---:|---:|
| 10,000 | library-chosen threads | 0.0011 | 106.7 | 8,889 |
| 100,000 | library-chosen threads | 0.0060 | 200.0 | 16,667 |
| 1,000,000 | library-chosen threads | 0.114 | 105.4 | 8,783 |
| 10,000,000 | library-chosen threads | 2.10 | 57.2 | 4,768 |

#### Charts

![Vector addition: median time vs n](images/va_time.png)

![Vector addition: useful bandwidth vs n](images/va_bandwidth.png)

![Vector addition: throughput vs n](images/va_throughput.png)

### Matrix Multiplication

#### A

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | 1 thread | 0.019 | 3.5 |
| 64 | 1 thread | 0.124 | 4.2 |
| 128 | 1 thread | 0.952 | 4.4 |
| 256 | 1 thread | 6.99 | 4.8 |
| 512 | 1 thread | 53.08 | 5.1 |
| 1024 | 1 thread | 415.4 | 5.2 |
| 2048 | 1 thread | 3,293.9 | 5.2 |

#### B

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | 1 worker | 0.036 | 1.8 |
| 64 | 4 workers | 0.090 | 5.8 |
| 128 | 4 workers | 0.289 | 14.5 |
| 256 | 8 workers | 0.964 | 34.8 |
| 512 | 8 workers | 9.49 | 28.3 |
| 1024 | 8 workers | 55.26 | 38.9 |
| 2048 | 8 workers | 484.3 | 35.5 |

#### B_pool

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | 1 worker | 0.023 | 2.8 |
| 64 | 4 workers | 0.050 | 10.4 |
| 128 | 8 workers | 0.266 | 15.8 |
| 256 | 8 workers | 0.919 | 36.5 |
| 512 | 8 workers | 6.76 | 39.7 |
| 1024 | 8 workers | 58.93 | 36.4 |
| 2048 | 8 workers | 493.3 | 34.8 |

#### C

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | 1 thread | 0.0059 | 11.1 |
| 64 | 1 thread | 0.031 | 17.1 |
| 128 | 1 thread | 0.158 | 26.5 |
| 256 | 1 thread | 1.54 | 21.8 |
| 512 | 1 thread | 12.16 | 22.1 |
| 1024 | 1 thread | 98.11 | 21.9 |
| 2048 | 1 thread | 806.3 | 21.3 |

#### D

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | 1 worker | 0.030 | 2.2 |
| 64 | 2 workers | 0.046 | 11.5 |
| 128 | 4 workers | 0.094 | 44.6 |
| 256 | 8 workers | 0.301 | 111.5 |
| 512 | 8 workers | 1.63 | 165.0 |
| 1024 | 8 workers | 12.49 | 171.9 |
| 2048 | 8 workers | 126.7 | 135.6 |

#### E

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | 1 worker, tile 64, 4/chunk, dynamic | 0.020 | 3.4 |
| 64 | 4 workers, tile 32, 1/chunk, dynamic | 0.051 | 10.2 |
| 128 | 8 workers, tile 32, 2/chunk, dynamic | 0.179 | 23.4 |
| 256 | 8 workers, tile 64, 2/chunk, dynamic | 0.882 | 38.0 |
| 512 | 8 workers, tile 64, 4/chunk, static | 6.97 | 38.5 |
| 1024 | 8 workers, tile 64, 4/chunk, static | 61.30 | 35.0 |
| 2048 | 8 workers, tile 64, 4/chunk, static | 544.1 | 31.6 |

#### E_simd

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 1024 | 8 workers, tile 64, 4/chunk, dynamic | 18.22 | 117.8 |
| 2048 | 8 workers, tile 64, 2/chunk, static | 179.1 | 95.9 |

#### E_2

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | 4 workers, tile 64×64, k-block 256, static | 0.028 | 2.4 |
| 64 | 4 workers, tile 64×64, k-block 256, static | 0.133 | 3.9 |
| 128 | 4 workers, tile 64×64, k-block 256, dynamic | 0.225 | 18.6 |
| 256 | 8 workers, tile 64×64, k-block 256, dynamic | 0.523 | 64.1 |
| 512 | 8 workers, tile 64×64, k-block 256, dynamic | 3.48 | 77.1 |
| 1024 | 8 workers, tile 64×64, k-block 256, static | 27.80 | 77.2 |
| 2048 | 8 workers, tile 64×64, k-block 256, dynamic | 222.4 | 77.2 |

#### E_simd_2

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | 4 workers, tile 64×64, k-block 256, dynamic | 0.037 | 1.8 |
| 64 | 4 workers, tile 64×64, k-block 256, dynamic | 0.032 | 16.3 |
| 128 | 4 workers, tile 64×64, k-block 256, dynamic | 0.105 | 40.0 |
| 256 | 8 workers, tile 64×64, k-block 256, static | 0.224 | 149.9 |
| 512 | 8 workers, tile 64×64, k-block 256, dynamic | 1.10 | 244.2 |
| 1024 | 8 workers, tile 64×64, k-block 256, dynamic | 8.49 | 253.0 |
| 2048 | 8 workers, tile 64×64, k-block 256, dynamic | 70.62 | 243.3 |

#### F kernel

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | GPU | 0.016 | 4.0 |
| 64 | GPU | 0.021 | 24.5 |
| 128 | GPU | 0.041 | 102.0 |
| 256 | GPU | 0.215 | 156.0 |
| 512 | GPU | 1.55 | 173.6 |
| 1024 | GPU | 6.20 | 346.3 |
| 2048 | GPU | 29.36 | 585.1 |

#### F resident

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | GPU | 0.221 | 0.3 |
| 64 | GPU | 0.242 | 2.2 |
| 128 | GPU | 0.255 | 16.4 |
| 256 | GPU | 0.438 | 76.7 |
| 512 | GPU | 1.78 | 150.6 |
| 1024 | GPU | 6.83 | 314.4 |
| 2048 | GPU | 30.12 | 570.3 |

#### F end-to-end

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | GPU | 0.223 | 0.3 |
| 64 | GPU | 0.248 | 2.1 |
| 128 | GPU | 0.274 | 15.3 |
| 256 | GPU | 0.437 | 76.7 |
| 512 | GPU | 0.764 | 351.3 |
| 1024 | GPU | 4.23 | 507.4 |
| 2048 | GPU | 31.28 | 549.2 |

#### Tuned — Apple Accelerate BLAS (SGEMM)

| n | Best setting | Median (ms) | Effective GFLOP/s |
|---|---|---:|---:|
| 32 | library-chosen threads | 0.0004 | 157.5 |
| 64 | library-chosen threads | 0.0010 | 503.2 |
| 128 | library-chosen threads | 0.0050 | 832.0 |
| 256 | library-chosen threads | 0.031 | 1,088.2 |
| 512 | library-chosen threads | 0.141 | 1,897.4 |
| 1024 | library-chosen threads | 1.10 | 1,953.3 |
| 2048 | library-chosen threads | 9.89 | 1,736.6 |

#### Charts

![Matrix multiplication: median time vs n](images/mm_time.png)

![Matrix multiplication: effective GFLOP/s vs n](images/mm_gflops.png)
