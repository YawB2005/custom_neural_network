#pragma once
#include <vector>
#include <functional>
#include <memory>
#include <iostream>
#include <random>
#include <cassert>
class Tensor {
    public:
      std::vector<float> data;
      std::vector<float> grad;
      std::vector<int> shape;
      bool requires_grad = false;

      Tensor(const std::vector<int>& shape, bool rg = false) {
        int n = numel();

        data.resize(n, 0.0f);
        if (rg) grad.resize(n, 0.0f);
      }

      static Tensor* zeros(const std::vector<int>& shape, bool rg = false) {
        return new Tensor(shape, rg);
      }

      static Tensor* radn(const std::vector<int>& shape,
        float mean=0.0f, float std=1.0f, bool rg=false) {
            auto* t = new Tensor(shape, rg);

            std::mt19937 rng(std::random_device{}());
            std::normal_distribution dist(mean,std);

            for (auto& v: t->data) v = dist(rng);
            return t;

        }

        static Tensor* xavier(int fan_in, int fan_out, bool rg=true) {
            float limit = std::sqrt(6.0f/ (fan_in + fan_out));
            auto* t = new Tensor({fan_in, fan_out}, rg);
            std::mt19937 rng(std::random_device{}());
            std::uniform_real_distribution dist(-limit, limit);
            for (auto& v : t->data) v = dist(rng);
            if (rg) t->grad.resize(t->numel(), 0.0f);
            return t;
        }

        Tensor* matmul(const Tensor* A, const Tensor* B){
            int m = A->shape[0], k = A->shape[1], n = B->shape[1];
            assert(k == B->shape[0]);
            auto* C = Tensor::zeros({m, n});

            for(int i = 0; i < m; ++i) {
                for(int j = 0; j < n; ++j) {
                    for(int p = 0; p < k; ++p) {
                        C->data[i*n+j] += A->data[i*k+p] * B->data[p*n+j];
                    }
                }
            }
            return C;
        }


      int numel() const {
        int n = 1;
        for (int d : shape) n*=d;
        return n;
      }
};