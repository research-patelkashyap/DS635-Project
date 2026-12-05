## How to Run

```bash
brew install cmake

git clone --depth 1 https://github.com/ggml-org/llama.cpp

cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON \
    -DGGML_CUDA=OFF

cmake --build build -j 10

ollama pull llama3.2:3b
ollama pull llama3.1:8b
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b

ollama list

python3 trace_models.py --models llama3.2:3b --ngl -1 0.5 0
python3 trace_models.py --models llama3.1:8b --ngl -1 0.5 0
python3 trace_models.py --models qwen2.5:3b --ngl -1 0.5 0
python3 trace_models.py --models qwen2.5:14b --ngl -1 0.5 0
```
