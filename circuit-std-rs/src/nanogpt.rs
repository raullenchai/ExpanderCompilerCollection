//! ZK-safe nanoGPT circuits for Expander (GKR prover).
//!
//! Architecture:
//!   - MLP: Linear → Chebyshev T₃ → Linear (with residual)
//!   - Attention: QKV projection → scaled dot product → relu³ → value aggregation
//!   - Full block: Attention + MLP with residual connections
//!
//! All weights are baked as constants. Input/output are private witnesses.
//! Field: M31 (p = 2³¹ - 1) with 8-bit quantized weights.

use expander_compiler::frontend::{Config, Define, RootAPI, Variable};

/// Convert signed i32 to M31 field element (u32 representation)
pub fn to_m31(x: i32) -> u32 {
    if x >= 0 {
        x as u32
    } else {
        // M31: p = 2^31 - 1 = 2147483647
        (2147483647i64 + x as i64) as u32
    }
}

/// Constant-weight linear layer (no bias): out[i] = sum_j(w[i][j] * x[j])
/// Weight × Variable multiplies fold into Add gates (free in GKR).
pub fn linear_no_bias<C: Config, B: RootAPI<C>>(
    builder: &mut B,
    input: &[Variable],
    w: &[Vec<i32>], // [out_dim x in_dim]
) -> Vec<Variable> {
    let out_dim = w.len();
    let in_dim = input.len();
    let mut output = Vec::with_capacity(out_dim);
    for i in 0..out_dim {
        let mut acc = builder.constant(0u32);
        for j in 0..in_dim {
            let w_const = builder.constant(to_m31(w[i][j]));
            let prod = builder.mul(w_const, input[j]);
            acc = builder.add(acc, prod);
        }
        output.push(acc);
    }
    output
}

/// Chebyshev T₃ activation: 4x³ - 3x (element-wise)
pub fn chebyshev_t3<C: Config, B: RootAPI<C>>(
    builder: &mut B,
    input: &[Variable],
) -> Vec<Variable> {
    let four = builder.constant(4u32);
    let three = builder.constant(3u32);
    input
        .iter()
        .map(|x| {
            let x2 = builder.mul(*x, *x);
            let x3 = builder.mul(x2, *x);
            let t1 = builder.mul(four, x3);
            let t2 = builder.mul(three, *x);
            builder.sub(t1, t2)
        })
        .collect()
}

/// Cube activation: x³ (simplified relu³ — purely algebraic, no comparison needed)
pub fn cube_activation<C: Config, B: RootAPI<C>>(
    builder: &mut B,
    input: &[Variable],
) -> Vec<Variable> {
    input
        .iter()
        .map(|x| {
            let x2 = builder.mul(*x, *x);
            builder.mul(x2, *x)
        })
        .collect()
}

/// Freivalds randomized matmul check: verify C = A * B
/// A: [m x k] row-major, B: [k x n] row-major, C: [m x n] row-major
/// All are circuit variables. 3 rounds for M31 soundness.
pub fn freivalds_check<C: Config, B: RootAPI<C>>(
    builder: &mut B,
    a: &[Variable], // [m * k] flattened
    b: &[Variable], // [k * n] flattened
    c: &[Variable], // [m * n] flattened (hint)
    m: usize,
    k: usize,
    n: usize,
) {
    for _ in 0..3 {
        let r = builder.get_random_value();

        // Random vector [1, r, r², ..., r^(n-1)]
        let mut rv = Vec::with_capacity(n);
        let one = builder.constant(1u32);
        rv.push(one);
        if n > 1 {
            rv.push(r);
            let mut challenge = r;
            for _ in 2..n {
                challenge = builder.mul(challenge, r);
                rv.push(challenge);
            }
        }

        let zero = builder.constant(0u32);

        // B*rv: [k] vector
        let mut b_rv: Vec<Variable> = (0..k)
            .map(|i| {
                let mut acc = zero;
                for j in 0..n {
                    let prod = builder.mul(b[i * n + j], rv[j]);
                    acc = builder.add(acc, prod);
                }
                acc
            })
            .collect();

        // A*(B*rv): [m] vector
        let a_b_rv: Vec<Variable> = (0..m)
            .map(|i| {
                let mut acc = zero;
                for j in 0..k {
                    let prod = builder.mul(a[i * k + j], b_rv[j]);
                    acc = builder.add(acc, prod);
                }
                acc
            })
            .collect();

        // C*rv: [m] vector
        let c_rv: Vec<Variable> = (0..m)
            .map(|i| {
                let mut acc = zero;
                for j in 0..n {
                    let prod = builder.mul(c[i * n + j], rv[j]);
                    acc = builder.add(acc, prod);
                }
                acc
            })
            .collect();

        // Assert A*(B*rv) == C*rv
        for i in 0..m {
            builder.assert_is_equal(a_b_rv[i], c_rv[i]);
        }
    }
}

/// Single-head self-attention in circuit.
///
/// Input: [seq_len * d_model] flattened
/// Wq, Wk, Wv, Wo: [d_model x d_model] constant weights
/// attn_scores_hint: [seq_len * seq_len] — prover-provided Q*Kᵀ result
/// attn_out_hint: [seq_len * d_model] — prover-provided cube(scores)*V result
///
/// Returns: [seq_len * d_model] with residual connection
pub fn attention_forward<C: Config, B: RootAPI<C>>(
    builder: &mut B,
    input: &[Variable],     // [S * D]
    wq: &[Vec<i32>],        // [D x D]
    wk: &[Vec<i32>],        // [D x D]
    wv: &[Vec<i32>],        // [D x D]
    wo: &[Vec<i32>],        // [D x D]
    attn_scores_hint: &[Variable], // [S * S]
    attn_out_hint: &[Variable],    // [S * D]
    seq_len: usize,
    d_model: usize,
) -> Vec<Variable> {
    // Per-token QKV projection (constant × variable → Add gates only)
    let mut q_flat = Vec::with_capacity(seq_len * d_model);
    let mut k_flat = Vec::with_capacity(seq_len * d_model);
    let mut v_flat = Vec::with_capacity(seq_len * d_model);

    for t in 0..seq_len {
        let token = &input[t * d_model..(t + 1) * d_model];
        let q_t = linear_no_bias(builder, token, wq);
        let k_t = linear_no_bias(builder, token, wk);
        let v_t = linear_no_bias(builder, token, wv);
        q_flat.extend(q_t);
        k_flat.extend(k_t);
        v_flat.extend(v_t);
    }

    // Transpose K: [S, D] → [D, S] for Q*Kᵀ
    let mut kt_flat = vec![builder.constant(0u32); d_model * seq_len];
    for i in 0..seq_len {
        for j in 0..d_model {
            kt_flat[j * seq_len + i] = k_flat[i * d_model + j];
        }
    }

    // Verify Q * Kᵀ == attn_scores_hint using Freivalds
    // Q: [S x D], Kᵀ: [D x S], scores: [S x S]
    freivalds_check(
        builder,
        &q_flat,
        &kt_flat,
        attn_scores_hint,
        seq_len,
        d_model,
        seq_len,
    );

    // Cube activation on scores (simplified relu³)
    let activated = cube_activation(builder, attn_scores_hint);

    // Verify activated * V == attn_out_hint using Freivalds
    // activated: [S x S], V: [S x D], attn_out: [S x D]
    freivalds_check(
        builder,
        &activated,
        &v_flat,
        attn_out_hint,
        seq_len,
        seq_len,
        d_model,
    );

    // Per-token output projection + residual
    let mut output = Vec::with_capacity(seq_len * d_model);
    for t in 0..seq_len {
        let attn_t = &attn_out_hint[t * d_model..(t + 1) * d_model];
        let proj_t = linear_no_bias(builder, attn_t, wo);
        for i in 0..d_model {
            let with_residual = builder.add(proj_t[i], input[t * d_model + i]);
            output.push(with_residual);
        }
    }

    output
}

/// Full transformer block: self-attention + MLP, both with residual connections.
///
/// Returns: [seq_len * d_model] output
pub fn transformer_block_forward<C: Config, B: RootAPI<C>>(
    builder: &mut B,
    input: &[Variable],     // [S * D]
    wq: &[Vec<i32>],
    wk: &[Vec<i32>],
    wv: &[Vec<i32>],
    wo: &[Vec<i32>],
    w1: &[Vec<i32>],        // MLP [D_hidden x D]
    b1: &[i32],
    w2: &[Vec<i32>],        // MLP [D x D_hidden]
    b2: &[i32],
    attn_scores_hint: &[Variable],
    attn_out_hint: &[Variable],
    seq_len: usize,
    d_model: usize,
) -> Vec<Variable> {
    // Self-attention sublayer (with residual inside attention_forward)
    let after_attn = attention_forward(
        builder,
        input,
        wq,
        wk,
        wv,
        wo,
        attn_scores_hint,
        attn_out_hint,
        seq_len,
        d_model,
    );

    // MLP sublayer per token (with residual inside mlp_forward)
    let d_hidden = w1.len();
    let mut output = Vec::with_capacity(seq_len * d_model);
    for t in 0..seq_len {
        let token = &after_attn[t * d_model..(t + 1) * d_model];
        let mlp_out = mlp_forward(builder, token, w1, b1, w2, b2);
        output.extend(mlp_out);
    }

    output
}

/// MLP block in circuit: out = W2 * chebyshev3(W1 * x + b1) + b2 + x (residual)
pub fn mlp_forward<C: Config, B: RootAPI<C>>(
    builder: &mut B,
    input: &[Variable],
    w1: &[Vec<i32>],
    b1: &[i32],
    w2: &[Vec<i32>],
    b2: &[i32],
) -> Vec<Variable> {
    let d_model = input.len();
    let d_hidden = w1.len();

    // Layer 1: hidden = W1 * input + b1
    let mut hidden = Vec::with_capacity(d_hidden);
    for i in 0..d_hidden {
        let mut acc = builder.constant(to_m31(b1[i]));
        for j in 0..d_model {
            let w = builder.constant(to_m31(w1[i][j]));
            let prod = builder.mul(w, input[j]);
            acc = builder.add(acc, prod);
        }
        hidden.push(acc);
    }

    // Chebyshev T3 activation: 4x³ - 3x
    let four = builder.constant(4u32);
    let three = builder.constant(3u32);
    let mut activated = Vec::with_capacity(d_hidden);
    for h in &hidden {
        let x2 = builder.mul(*h, *h);
        let x3 = builder.mul(x2, *h);
        let t1 = builder.mul(four, x3);
        let t2 = builder.mul(three, *h);
        let act = builder.sub(t1, t2);
        activated.push(act);
    }

    // Layer 2: output = W2 * activated + b2
    let mut output = Vec::with_capacity(d_model);
    for i in 0..d_model {
        let mut acc = builder.constant(to_m31(b2[i]));
        for j in 0..d_hidden {
            let w = builder.constant(to_m31(w2[i][j]));
            let prod = builder.mul(w, activated[j]);
            acc = builder.add(acc, prod);
        }
        // Residual connection: output += input
        acc = builder.add(acc, input[i]);
        output.push(acc);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use expander_compiler::frontend::*;
    use serdes::ExpSerde;
    use std::time::Instant;

    // ================================================================
    // Test 1: Tiny MLP (d=4) — verify Chebyshev T₃ arithmetic
    // ================================================================

    declare_circuit!(TinyMLPCircuit {
        input: [Variable; 4],
        output: [Variable; 4],
    });

    impl<C: Config> Define<C> for TinyMLPCircuit<Variable> {
        fn define<Builder: RootAPI<C>>(&self, builder: &mut Builder) {
            let four = builder.constant(4u32);
            let three = builder.constant(3u32);

            for i in 0..4 {
                let x = self.input[i];
                let x2 = builder.mul(x, x);
                let x3 = builder.mul(x2, x);
                let t1 = builder.mul(four, x3);
                let t2 = builder.mul(three, x);
                let act = builder.sub(t1, t2);
                builder.assert_is_equal(act, self.output[i]);
            }
        }
    }

    #[test]
    fn test_tiny_mlp_m31() {
        let circuit = TinyMLPCircuit {
            input: [Variable::default(); 4],
            output: [Variable::default(); 4],
        };

        let compile_result: CompileResult<M31Config> =
            compile(&circuit, CompileOptions::default()).unwrap();

        type F = CircuitField<M31Config>;

        let assignment = TinyMLPCircuit::<F> {
            input: [F::from(2u32), F::from(3u32), F::from(5u32), F::from(7u32)],
            output: [
                F::from(26u32),   // T3(2)
                F::from(99u32),   // T3(3)
                F::from(485u32),  // T3(5)
                F::from(1351u32), // T3(7)
            ],
        };

        let witness = compile_result
            .witness_solver
            .solve_witness(&assignment)
            .unwrap();
        let output = compile_result.layered_circuit.run(&witness);
        assert_eq!(output, vec![true]);
        println!("✓ TinyMLP (T₃ only) passed with M31");
    }

    #[test]
    fn test_tiny_mlp_bn254() {
        let circuit = TinyMLPCircuit {
            input: [Variable::default(); 4],
            output: [Variable::default(); 4],
        };

        let compile_result: CompileResult<BN254Config> =
            compile(&circuit, CompileOptions::default()).unwrap();

        type F = CircuitField<BN254Config>;

        let assignment = TinyMLPCircuit::<F> {
            input: [F::from(2u32), F::from(3u32), F::from(5u32), F::from(7u32)],
            output: [
                F::from(26u32),
                F::from(99u32),
                F::from(485u32),
                F::from(1351u32),
            ],
        };

        let witness = compile_result
            .witness_solver
            .solve_witness(&assignment)
            .unwrap();
        let output = compile_result.layered_circuit.run(&witness);
        assert_eq!(output, vec![true]);
        println!("✓ TinyMLP (T₃ only) passed with BN254");
    }

    // ================================================================
    // Test 2: Realistic MLP layer (d_model=32, d_hidden=128)
    // Matches our autoresearch 28K nanoGPT model dimensions
    // ================================================================

    const D_MODEL: usize = 32;
    const D_HIDDEN: usize = 128; // 4 * d_model

    declare_circuit!(RealisticMLPCircuit {
        input: [Variable; D_MODEL],
        output: [Variable; D_MODEL],
    });

    impl<C: Config> Define<C> for RealisticMLPCircuit<Variable> {
        fn define<Builder: RootAPI<C>>(&self, builder: &mut Builder) {
            // Random but deterministic weights for testing
            // In production, these come from the trained PyTorch model
            let seed = 42u32;

            // W1: [d_hidden x d_model] — small random values
            let w1: Vec<Vec<i32>> = (0..D_HIDDEN)
                .map(|i| {
                    (0..D_MODEL)
                        .map(|j| {
                            // Simple deterministic "random" weight in [-5, 5]
                            (((i * 17 + j * 31 + seed as usize) % 11) as i32) - 5
                        })
                        .collect()
                })
                .collect();
            let b1: Vec<i32> = vec![0; D_HIDDEN];

            // W2: [d_model x d_hidden]
            let w2: Vec<Vec<i32>> = (0..D_MODEL)
                .map(|i| {
                    (0..D_HIDDEN)
                        .map(|j| (((i * 13 + j * 23 + seed as usize) % 11) as i32) - 5)
                        .collect()
                })
                .collect();
            let b2: Vec<i32> = vec![0; D_MODEL];

            // Forward pass
            let result = mlp_forward(builder, &self.input, &w1, &b1, &w2, &b2);

            // Assert output matches
            for i in 0..D_MODEL {
                builder.assert_is_equal(result[i], self.output[i]);
            }
        }
    }

    /// Compute MLP forward pass natively (for generating correct assignment)
    fn native_mlp_forward(input: &[i64], w1: &[Vec<i32>], b1: &[i32], w2: &[Vec<i32>], b2: &[i32]) -> Vec<i64> {
        let d_hidden = w1.len();
        let d_model = input.len();

        // Layer 1
        let mut hidden: Vec<i64> = (0..d_hidden)
            .map(|i| {
                let mut acc = b1[i] as i64;
                for j in 0..d_model {
                    acc += w1[i][j] as i64 * input[j];
                }
                acc
            })
            .collect();

        // Chebyshev T3
        for h in &mut hidden {
            let x = *h;
            *h = 4 * x * x * x - 3 * x;
        }

        // Layer 2 + residual
        (0..d_model)
            .map(|i| {
                let mut acc = b2[i] as i64;
                for j in 0..d_hidden {
                    acc += w2[i][j] as i64 * hidden[j];
                }
                acc + input[i] // residual
            })
            .collect()
    }

    #[test]
    fn test_realistic_mlp_m31() {
        let t0 = Instant::now();

        let circuit = RealisticMLPCircuit {
            input: [Variable::default(); D_MODEL],
            output: [Variable::default(); D_MODEL],
        };

        let compile_time = t0.elapsed();
        let t1 = Instant::now();

        let compile_result: CompileResult<M31Config> =
            compile(&circuit, CompileOptions::default()).unwrap();

        let compile_done = t1.elapsed();
        println!(
            "Compiled: {} segments, {} layers, totalCost=?",
            "?", "?"
        );
        println!("Compile time: {:?}", compile_done);

        // Generate same weights as in define()
        let seed = 42u32;
        let w1: Vec<Vec<i32>> = (0..D_HIDDEN)
            .map(|i| {
                (0..D_MODEL)
                    .map(|j| (((i * 17 + j * 31 + seed as usize) % 11) as i32) - 5)
                    .collect()
            })
            .collect();
        let b1 = vec![0i32; D_HIDDEN];
        let w2: Vec<Vec<i32>> = (0..D_MODEL)
            .map(|i| {
                (0..D_HIDDEN)
                    .map(|j| (((i * 13 + j * 23 + seed as usize) % 11) as i32) - 5)
                    .collect()
            })
            .collect();
        let b2 = vec![0i32; D_MODEL];

        // Input: small values
        let input_vals: Vec<i64> = (0..D_MODEL).map(|i| (i as i64 + 1)).collect();

        // Compute expected output natively
        let expected = native_mlp_forward(&input_vals, &w1, &b1, &w2, &b2);

        type F = CircuitField<M31Config>;
        const P: i64 = 2147483647; // M31 modulus

        let input_field: [F; D_MODEL] = std::array::from_fn(|i| F::from(input_vals[i] as u32));
        let output_field: [F; D_MODEL] = std::array::from_fn(|i| {
            // Reduce expected value mod p
            let v = expected[i].rem_euclid(P);
            F::from(v as u32)
        });

        let assignment = RealisticMLPCircuit::<F> {
            input: input_field,
            output: output_field,
        };

        let t2 = Instant::now();
        let witness = compile_result
            .witness_solver
            .solve_witness(&assignment)
            .unwrap();
        let witness_time = t2.elapsed();

        let t3 = Instant::now();
        let output = compile_result.layered_circuit.run(&witness);
        let verify_time = t3.elapsed();

        assert_eq!(output, vec![true], "Realistic MLP circuit failed!");
        println!(
            "✓ RealisticMLP (d=32, h=128) passed: witness={:?}, verify={:?}",
            witness_time, verify_time
        );

        // Serialize circuit + witness for Expander prover benchmark
        let circuit_path = "test_mlp_circuit.txt";
        let witness_path = "test_mlp_witness.txt";

        let file = std::fs::File::create(circuit_path).unwrap();
        compile_result
            .layered_circuit
            .serialize_into(std::io::BufWriter::new(file))
            .unwrap();

        let file = std::fs::File::create(witness_path).unwrap();
        witness.serialize_into(std::io::BufWriter::new(file)).unwrap();

        let circuit_size = std::fs::metadata(circuit_path).unwrap().len();
        let witness_size = std::fs::metadata(witness_path).unwrap().len();
        println!(
            "Serialized: circuit={:.1}KB, witness={:.1}KB",
            circuit_size as f64 / 1024.0,
            witness_size as f64 / 1024.0
        );

        // Don't cleanup — we'll use these for Expander prover benchmark
        println!("Files ready for Expander prover at:");
        println!("  circuit: {}", circuit_path);
        println!("  witness: {}", witness_path);
    }

    // ================================================================
    // Test 3: Larger MLP (d_model=64, d_hidden=256) — 207K model size
    // ================================================================

    const D_MODEL_LG: usize = 64;
    const D_HIDDEN_LG: usize = 256;

    declare_circuit!(LargerMLPCircuit {
        input: [Variable; D_MODEL_LG],
        output: [Variable; D_MODEL_LG],
    });

    impl<C: Config> Define<C> for LargerMLPCircuit<Variable> {
        fn define<Builder: RootAPI<C>>(&self, builder: &mut Builder) {
            let seed = 42u32;
            let w1: Vec<Vec<i32>> = (0..D_HIDDEN_LG)
                .map(|i| {
                    (0..D_MODEL_LG)
                        .map(|j| (((i * 17 + j * 31 + seed as usize) % 11) as i32) - 5)
                        .collect()
                })
                .collect();
            let b1 = vec![0i32; D_HIDDEN_LG];
            let w2: Vec<Vec<i32>> = (0..D_MODEL_LG)
                .map(|i| {
                    (0..D_HIDDEN_LG)
                        .map(|j| (((i * 13 + j * 23 + seed as usize) % 11) as i32) - 5)
                        .collect()
                })
                .collect();
            let b2 = vec![0i32; D_MODEL_LG];

            let result = mlp_forward(builder, &self.input, &w1, &b1, &w2, &b2);
            for i in 0..D_MODEL_LG {
                builder.assert_is_equal(result[i], self.output[i]);
            }
        }
    }

    #[test]
    fn test_larger_mlp_m31() {
        let t0 = Instant::now();

        let circuit = LargerMLPCircuit {
            input: [Variable::default(); D_MODEL_LG],
            output: [Variable::default(); D_MODEL_LG],
        };

        let compile_result: CompileResult<M31Config> =
            compile(&circuit, CompileOptions::default()).unwrap();
        let compile_time = t0.elapsed();

        let seed = 42u32;
        let w1: Vec<Vec<i32>> = (0..D_HIDDEN_LG)
            .map(|i| {
                (0..D_MODEL_LG)
                    .map(|j| (((i * 17 + j * 31 + seed as usize) % 11) as i32) - 5)
                    .collect()
            })
            .collect();
        let b1 = vec![0i32; D_HIDDEN_LG];
        let w2: Vec<Vec<i32>> = (0..D_MODEL_LG)
            .map(|i| {
                (0..D_HIDDEN_LG)
                    .map(|j| (((i * 13 + j * 23 + seed as usize) % 11) as i32) - 5)
                    .collect()
            })
            .collect();
        let b2 = vec![0i32; D_MODEL_LG];

        let input_vals: Vec<i64> = (0..D_MODEL_LG).map(|i| (i as i64 + 1)).collect();
        let expected = native_mlp_forward(&input_vals, &w1, &b1, &w2, &b2);

        type F = CircuitField<M31Config>;
        const P: i64 = 2147483647;

        let input_field: [F; D_MODEL_LG] = std::array::from_fn(|i| F::from(input_vals[i] as u32));
        let output_field: [F; D_MODEL_LG] = std::array::from_fn(|i| {
            let v = expected[i].rem_euclid(P);
            F::from(v as u32)
        });

        let assignment = LargerMLPCircuit::<F> {
            input: input_field,
            output: output_field,
        };

        let t1 = Instant::now();
        let witness = compile_result
            .witness_solver
            .solve_witness(&assignment)
            .unwrap();
        let witness_time = t1.elapsed();

        let t2 = Instant::now();
        let output = compile_result.layered_circuit.run(&witness);
        let verify_time = t2.elapsed();

        assert_eq!(output, vec![true]);
        println!(
            "✓ LargerMLP (d=64, h=256) passed: compile={:?}, witness={:?}, verify={:?}",
            compile_time, witness_time, verify_time
        );

        // Serialize for Expander prover
        let circuit_path = "test_mlp_large_circuit.txt";
        let witness_path = "test_mlp_large_witness.txt";

        let file = std::fs::File::create(circuit_path).unwrap();
        compile_result
            .layered_circuit
            .serialize_into(std::io::BufWriter::new(file))
            .unwrap();

        let file = std::fs::File::create(witness_path).unwrap();
        witness.serialize_into(std::io::BufWriter::new(file)).unwrap();

        let circuit_size = std::fs::metadata(circuit_path).unwrap().len();
        let witness_size = std::fs::metadata(witness_path).unwrap().len();
        println!(
            "Serialized: circuit={:.1}KB, witness={:.1}KB",
            circuit_size as f64 / 1024.0,
            witness_size as f64 / 1024.0
        );
    }

    // ================================================================
    // Test 4: Full Transformer Block (attention + MLP)
    // d_model=32, seq_len=4, d_hidden=128, single-head
    // Components: QKV proj → Q*Kᵀ (Freivalds) → x³ → attn*V (Freivalds) → Wo → MLP
    // ================================================================

    const TB_D: usize = 32;    // d_model
    const TB_S: usize = 4;     // seq_len
    const TB_H: usize = 128;   // d_hidden (MLP)
    const M31_P: i128 = 2147483647;

    fn m31_mod(x: i128) -> i128 {
        ((x % M31_P) + M31_P) % M31_P
    }

    /// Native linear (no bias) over M31
    fn native_linear_m31(input: &[i128], w: &[Vec<i32>]) -> Vec<i128> {
        let out_dim = w.len();
        let in_dim = input.len();
        (0..out_dim)
            .map(|i| {
                let mut acc: i128 = 0;
                for j in 0..in_dim {
                    acc += w[i][j] as i128 * input[j];
                }
                m31_mod(acc)
            })
            .collect()
    }

    /// Native matmul over M31: C = A * B
    fn native_matmul_m31(a: &[i128], b: &[i128], m: usize, k: usize, n: usize) -> Vec<i128> {
        let mut c = vec![0i128; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc: i128 = 0;
                for l in 0..k {
                    acc += a[i * k + l] * b[l * n + j];
                }
                c[i * n + j] = m31_mod(acc);
            }
        }
        c
    }

    /// Native cube over M31: x³ mod p
    fn native_cube_m31(input: &[i128]) -> Vec<i128> {
        input.iter().map(|x| m31_mod(m31_mod(x * x) * x)).collect()
    }

    /// Native MLP forward over M31 (for transformer block)
    fn native_mlp_forward_m31(
        input: &[i128], w1: &[Vec<i32>], b1: &[i32],
        w2: &[Vec<i32>], b2: &[i32],
    ) -> Vec<i128> {
        let d_hidden = w1.len();
        let d_model = input.len();

        // Layer 1
        let mut hidden: Vec<i128> = (0..d_hidden)
            .map(|i| {
                let mut acc = b1[i] as i128;
                for j in 0..d_model {
                    acc += w1[i][j] as i128 * input[j];
                }
                m31_mod(acc)
            })
            .collect();

        // Chebyshev T3 mod p: 4x³ - 3x
        for h in &mut hidden {
            let x = *h;
            let x2 = m31_mod(x * x);
            let x3 = m31_mod(x2 * x);
            *h = m31_mod(4 * x3 - 3 * x);
        }

        // Layer 2 + residual
        (0..d_model)
            .map(|i| {
                let mut acc = b2[i] as i128;
                for j in 0..d_hidden {
                    acc += w2[i][j] as i128 * hidden[j];
                }
                m31_mod(acc + input[i])
            })
            .collect()
    }

    /// Generate deterministic weights for dimension [rows x cols]
    fn gen_weights(rows: usize, cols: usize, seed: usize) -> Vec<Vec<i32>> {
        (0..rows)
            .map(|i| {
                (0..cols)
                    .map(|j| (((i * 17 + j * 31 + seed) % 11) as i32) - 5)
                    .collect()
            })
            .collect()
    }

    declare_circuit!(TransformerBlockCircuit {
        input: [Variable; TB_S * TB_D],
        output: [Variable; TB_S * TB_D],
        attn_scores: [Variable; TB_S * TB_S],
        attn_out: [Variable; TB_S * TB_D],
    });

    impl<C: Config> Define<C> for TransformerBlockCircuit<Variable> {
        fn define<Builder: RootAPI<C>>(&self, builder: &mut Builder) {
            // Constant weights (deterministic pseudo-random)
            let wq = gen_weights(TB_D, TB_D, 100);
            let wk = gen_weights(TB_D, TB_D, 200);
            let wv = gen_weights(TB_D, TB_D, 300);
            let wo = gen_weights(TB_D, TB_D, 400);
            let w1 = gen_weights(TB_H, TB_D, 500);
            let b1 = vec![0i32; TB_H];
            let w2 = gen_weights(TB_D, TB_H, 600);
            let b2 = vec![0i32; TB_D];

            let result = transformer_block_forward(
                builder,
                &self.input,
                &wq, &wk, &wv, &wo,
                &w1, &b1, &w2, &b2,
                &self.attn_scores,
                &self.attn_out,
                TB_S,
                TB_D,
            );

            for i in 0..TB_S * TB_D {
                builder.assert_is_equal(result[i], self.output[i]);
            }
        }
    }

    #[test]
    fn test_transformer_block_m31() {
        let t0 = Instant::now();

        let circuit = TransformerBlockCircuit {
            input: [Variable::default(); TB_S * TB_D],
            output: [Variable::default(); TB_S * TB_D],
            attn_scores: [Variable::default(); TB_S * TB_S],
            attn_out: [Variable::default(); TB_S * TB_D],
        };

        let compile_result: CompileResult<M31Config> =
            compile(&circuit, CompileOptions::default()).unwrap();
        let compile_time = t0.elapsed();
        println!("Transformer block compile time: {:?}", compile_time);

        // Generate same weights
        let wq = gen_weights(TB_D, TB_D, 100);
        let wk = gen_weights(TB_D, TB_D, 200);
        let wv = gen_weights(TB_D, TB_D, 300);
        let wo = gen_weights(TB_D, TB_D, 400);
        let w1 = gen_weights(TB_H, TB_D, 500);
        let b1 = vec![0i32; TB_H];
        let w2 = gen_weights(TB_D, TB_H, 600);
        let b2 = vec![0i32; TB_D];

        // Input: small values, reduced mod p
        let input_vals: Vec<i128> = (0..TB_S * TB_D)
            .map(|i| m31_mod((i as i128 + 1) % 100))
            .collect();

        // ---- Native forward pass over M31 ----

        // QKV projection per token
        let mut q_flat = Vec::new();
        let mut k_flat = Vec::new();
        let mut v_flat = Vec::new();
        for t in 0..TB_S {
            let token = &input_vals[t * TB_D..(t + 1) * TB_D];
            q_flat.extend(native_linear_m31(token, &wq));
            k_flat.extend(native_linear_m31(token, &wk));
            v_flat.extend(native_linear_m31(token, &wv));
        }

        // Transpose K: [S,D] → [D,S]
        let mut kt_flat = vec![0i128; TB_D * TB_S];
        for i in 0..TB_S {
            for j in 0..TB_D {
                kt_flat[j * TB_S + i] = k_flat[i * TB_D + j];
            }
        }

        // Attention scores: Q * Kᵀ = [S x S]
        let attn_scores_native = native_matmul_m31(&q_flat, &kt_flat, TB_S, TB_D, TB_S);

        // Cube activation
        let activated = native_cube_m31(&attn_scores_native);

        // Attention output: activated * V = [S x D]
        let attn_out_native = native_matmul_m31(&activated, &v_flat, TB_S, TB_S, TB_D);

        // Output projection + residual per token
        let mut after_attn = Vec::new();
        for t in 0..TB_S {
            let attn_t = &attn_out_native[t * TB_D..(t + 1) * TB_D];
            let proj = native_linear_m31(attn_t, &wo);
            for i in 0..TB_D {
                after_attn.push(m31_mod(proj[i] + input_vals[t * TB_D + i]));
            }
        }

        // MLP per token (with residual)
        let mut output_native = Vec::new();
        for t in 0..TB_S {
            let token = &after_attn[t * TB_D..(t + 1) * TB_D];
            let mlp_out = native_mlp_forward_m31(token, &w1, &b1, &w2, &b2);
            output_native.extend(mlp_out);
        }

        // ---- Build witness assignment ----
        type F = CircuitField<M31Config>;

        let to_field = |v: &[i128]| -> Vec<F> {
            v.iter().map(|x| F::from(*x as u32)).collect()
        };

        let input_f: Vec<F> = to_field(&input_vals);
        let output_f: Vec<F> = to_field(&output_native);
        let scores_f: Vec<F> = to_field(&attn_scores_native);
        let attn_out_f: Vec<F> = to_field(&attn_out_native);

        let assignment = TransformerBlockCircuit::<F> {
            input: input_f.try_into().unwrap(),
            output: output_f.try_into().unwrap(),
            attn_scores: scores_f.try_into().unwrap(),
            attn_out: attn_out_f.try_into().unwrap(),
        };

        let t1 = Instant::now();
        let witness = compile_result
            .witness_solver
            .solve_witness(&assignment)
            .unwrap();
        let witness_time = t1.elapsed();

        let t2 = Instant::now();
        let output = compile_result.layered_circuit.run(&witness);
        let verify_time = t2.elapsed();

        assert_eq!(output, vec![true], "Transformer block circuit FAILED!");
        println!(
            "✓ TransformerBlock (d={}, seq={}, h={}) passed: compile={:?}, witness={:?}, verify={:?}",
            TB_D, TB_S, TB_H, compile_time, witness_time, verify_time
        );

        // Serialize for Expander prover
        let circuit_path = "test_transformer_circuit.txt";
        let witness_path = "test_transformer_witness.txt";

        let file = std::fs::File::create(circuit_path).unwrap();
        compile_result
            .layered_circuit
            .serialize_into(std::io::BufWriter::new(file))
            .unwrap();

        let file = std::fs::File::create(witness_path).unwrap();
        witness.serialize_into(std::io::BufWriter::new(file)).unwrap();

        let circuit_size = std::fs::metadata(circuit_path).unwrap().len();
        let witness_size = std::fs::metadata(witness_path).unwrap().len();
        println!(
            "Serialized: circuit={:.1}KB, witness={:.1}KB",
            circuit_size as f64 / 1024.0,
            witness_size as f64 / 1024.0
        );
        println!("Files ready for Expander prover:");
        println!("  circuit: {circuit_path}");
        println!("  witness: {witness_path}");
    }
}
