# Changelog

## [0.1.16](https://github.com/defilantech/dluth/compare/v0.1.15...v0.1.16) (2027-01-02)


### Features

* **comm,serve:** detect multi-node peer loss, enforce timeouts, and degrade /health ([#308](https://github.com/defilantech/dluth/issues/308)) ([7e00da7](https://github.com/defilantech/dluth/commit/7e00da763963bed67da9ead6799ef6e27472cd33))
* **serve,model:** add min_p sampling and X-API-Key authentication ([#310](https://github.com/defilantech/dluth/issues/310)) ([f0a3c29](https://github.com/defilantech/dluth/commit/f0a3c29a044cc7becd34ed28517d306f50795458))
* **serve:** emit standard OpenAI error.code values ([#306](https://github.com/defilantech/dluth/issues/306)) ([e35e0f9](https://github.com/defilantech/dluth/commit/e35e0f950831cd39380248069a963e133bd03eca))
* **serve:** expose context_length and capabilities in GET /v1/models ([#309](https://github.com/defilantech/dluth/issues/309)) ([b2d5eb0](https://github.com/defilantech/dluth/commit/b2d5eb061cd294c3d721163a9ffa6722f1838de8))
* **serve:** map Ling-3.3 reasoning_effort to thinking budgets and accept chat_template_kwargs.enable_thinking ([#270](https://github.com/defilantech/dluth/issues/270)) ([70a637f](https://github.com/defilantech/dluth/commit/70a637f21c8e3eb6d58e10ecf1b14bb8a07a105f))
* **serve:** reclaim cancelled active slots before admitting queued requests ([#307](https://github.com/defilantech/dluth/issues/307)) ([9e958cd](https://github.com/defilantech/dluth/commit/9e958cd5b7c2905290d6928c1b8afa73b4901adf))


### Bug Fixes

* **serve:** suppress empty EOS after forced Ling-3.3 think close ([#272](https://github.com/defilantech/dluth/issues/272)) ([c47eb8c](https://github.com/defilantech/dluth/commit/c47eb8c93b56f0fa9f0ea5c2bcf42c00ac36d674))


### Performance Improvements

* **cuda:** reclaim DeepSeek-V4.1 1M scratch headroom and shard DSA indexer across ranks ([#314](https://github.com/defilantech/dluth/issues/314)) ([93034c1](https://github.com/defilantech/dluth/commit/93034c16443ab3bd999bb73684ad327a9ce7935e))
* **serve:** use O(1) 1M SuffixIndex and hybrid DSpark tail for DeepSeek-V4.1 ([#313](https://github.com/defilantech/dluth/issues/313)) ([c46dfbe](https://github.com/defilantech/dluth/commit/c46dfbe501a99ec1c5d0f3f5f842485dbb8fb4df))


### Documentation

* **analysis:** add gap analysis of dluth vs warpgrid v1.0.0 ([#273](https://github.com/defilantech/dluth/issues/273)) ([895ab6c](https://github.com/defilantech/dluth/commit/895ab6c36724a9b7eb9bc2a18d30b02e0eadd397))

## [0.1.15](https://github.com/defilantech/dluth/compare/v0.1.14...v0.1.15) (2027-01-01)


### Features

* **ling3:** add config loader, Bailing BPE prompt/parser, weight validator, and tiny fixture ([#256](https://github.com/defilantech/dluth/issues/256)) ([e5d2cd6](https://github.com/defilantech/dluth/commit/e5d2cd6f0409ab919893291babcb180f313ffe93))
* **ling3:** add vision/video serving, 512K FP8 KV, and 1,100+ tok/s GB10 prefill ([#267](https://github.com/defilantech/dluth/issues/267)) ([90d073c](https://github.com/defilantech/dluth/commit/90d073c303eb1ef849b5433acd68d840d634e02e))
* **model:** implement Ling-3.3-flash CPU reference forward pass ([#257](https://github.com/defilantech/dluth/issues/257)) ([43e3baa](https://github.com/defilantech/dluth/commit/43e3baa81b611fe5bed5e28330bcaf09eccae78a))
* **serve:** add Ling-3.3-flash multi-node serving, DSpark drafting, and GB10 optimizations ([#260](https://github.com/defilantech/dluth/issues/260)) ([782d758](https://github.com/defilantech/dluth/commit/782d758c5cd0486aad1dd5298bb0c015d2bab73e))


### Performance Improvements

* **ling3:** add 512K suffix index, batched CSA indexer, interleaved EP=3 shards, and zero-snapshot KDA replay ([#269](https://github.com/defilantech/dluth/issues/269)) ([aae6259](https://github.com/defilantech/dluth/commit/aae62599be72a038ba70330c7eda4633d84874ec))
* **ling3:** add split-K MLA decode, zero-copy RDMA_WRITE_WITH_IMM AllGather, and fused prefill kernels ([#268](https://github.com/defilantech/dluth/issues/268)) ([9f9b2bf](https://github.com/defilantech/dluth/commit/9f9b2bf84c7f7c78ca2343157109c2bffea00233))

## [0.1.14](https://github.com/defilantech/dluth/compare/v0.1.13...v0.1.14) (2026-12-30)


### Performance Improvements

* **cuda:** accelerate DeepSeek-V4.1 prefill FlashMQA, FP8 GEMMs, MoE epilogues, and BF16 post-mix ([#248](https://github.com/defilantech/dluth/issues/248)) ([335b15c](https://github.com/defilantech/dluth/commit/335b15ce6ecae22fa31f5fffc758d7532edf104d))
* **cuda:** DeepSeek-V4.1 adaptive DSpark stopping, 15-token suffix verify, and near-logit filter ([#246](https://github.com/defilantech/dluth/issues/246)) ([4f6de53](https://github.com/defilantech/dluth/commit/4f6de53bfd223a3faa754913aa674eba988a0144))
* **cuda:** DeepSeek-V4.1 Engram hot-row cache, float4 inject, and NEON/triangle RDMA ([#247](https://github.com/defilantech/dluth/issues/247)) ([e084fda](https://github.com/defilantech/dluth/commit/e084fda52f584df08b7d313591ac7410a82774ab))

## [0.1.13](https://github.com/defilantech/dluth/compare/v0.1.12...v0.1.13) (2026-12-29)


### Features

* **hip:** add NemoChonk host prefix snapshot cache and served-turn replay ([#223](https://github.com/defilantech/dluth/issues/223)) ([c31d20a](https://github.com/defilantech/dluth/commit/c31d20ab79b29f130bfbd1dbf8a9c81bdd45d12a))
* **hip:** add opt-in Q8_0 target linear quantization for NemoChonk ([#224](https://github.com/defilantech/dluth/issues/224)) ([8703ed3](https://github.com/defilantech/dluth/commit/8703ed360f8c7fdae41a0c803484a76ae22f98d0))


### Performance Improvements

* **hip:** add all-in-LDS chunked WY GDP and fused wide-residual passes for NemoChonk ([#221](https://github.com/defilantech/dluth/issues/221)) ([3ffebd3](https://github.com/defilantech/dluth/commit/3ffebd31ab1ee790c6ebc875b0965b1da20809d3))
* **hip:** add HIP Graph verify, Q4 draft head, adaptive MTP, and n-gram lookup for NemoChonk ([#222](https://github.com/defilantech/dluth/issues/222)) ([c080a91](https://github.com/defilantech/dluth/commit/c080a91d6e7e3195abe2c38f855555eed86cf545))
* **hip:** add v_dot2_f32_bf16 verify GEMMs, strided MoE, and GPU near-best candidate filter ([#228](https://github.com/defilantech/dluth/issues/228)) ([5848369](https://github.com/defilantech/dluth/commit/5848369fbb8fd399f4697918588767a65439b558))
* **hip:** add WMMA FlashMQA and zero-byte row-K rotation for NemoChonk ([#225](https://github.com/defilantech/dluth/issues/225)) ([810955b](https://github.com/defilantech/dluth/commit/810955b19e30f33e8d41fe15216404590c29ead5))
* **hip:** calibrate adaptive MTP confidence gate for Q8 target linear verify cost ([#229](https://github.com/defilantech/dluth/issues/229)) ([6648b51](https://github.com/defilantech/dluth/commit/6648b5114e7b1b45914f38f1bf9877956f491a49))
* **hip:** fuse parallel GDP WY and widen MXFP4 MoE prefill/decode for NemoChonk ([#226](https://github.com/defilantech/dluth/issues/226)) ([a14c448](https://github.com/defilantech/dluth/commit/a14c44800d168779f64d9fb08f268fb0ac795af6))
* **hip:** raise NemoChonk prefill batch to 4096 with L2-swizzled WMMA and 8-lane MoE decode ([#219](https://github.com/defilantech/dluth/issues/219)) ([b3bcccf](https://github.com/defilantech/dluth/commit/b3bcccf099c93f3b84f6a3253321665e90b62a4d))
* **hip:** unify FP32/FP8 FlashMQA, add wide WMMA and fused decode GDP, and widen suffix verification ([#227](https://github.com/defilantech/dluth/issues/227)) ([b53f2db](https://github.com/defilantech/dluth/commit/b53f2db48995d5668569241077dc9479f33346d2))

## [0.1.12](https://github.com/defilantech/dluth/compare/v0.1.11...v0.1.12) (2026-12-29)


### Features

* **hip:** add AMD Strix Halo (gfx1151) HIP backend, vecadd, and probe ([#209](https://github.com/defilantech/dluth/issues/209)) ([2fc3927](https://github.com/defilantech/dluth/commit/2fc3927a8948b5de9f74cca9703c233120030d04))
* **hip:** run and serve NemoChonk-Nano-95B-A7B on AMD Strix Halo (gfx1151) ([#213](https://github.com/defilantech/dluth/issues/213)) ([3c23a0d](https://github.com/defilantech/dluth/commit/3c23a0d3d4d89c0ba30b638c6f9d276108f570ec))
* **nemochonk:** add 3-token MoE MTP speculation and batched gfx1151 prefill ([#215](https://github.com/defilantech/dluth/issues/215)) ([bc9f76a](https://github.com/defilantech/dluth/commit/bc9f76a9bbc9f43259dd1ce3ee6b26875332cf54)), closes [#207](https://github.com/defilantech/dluth/issues/207) [#204](https://github.com/defilantech/dluth/issues/204)
* **nemochonk:** add 30-layer Pixtral vision encoder and staged HIP weight upload ([#216](https://github.com/defilantech/dluth/issues/216)) ([44bc4f3](https://github.com/defilantech/dluth/commit/44bc4f33b00c9059e14bb2f906f2af57938132d4))
* **nemochonk:** add CPU reference forward pass, tiny fixture, and golden tests ([#212](https://github.com/defilantech/dluth/issues/212)) ([3823290](https://github.com/defilantech/dluth/commit/382329081c24680b10071e19c57d3f355dddf957))
* **nemochonk:** add params.json config, weight validator, and Tekken v15 tokenizer ([#210](https://github.com/defilantech/dluth/issues/210)) ([bb4de84](https://github.com/defilantech/dluth/commit/bb4de848d99169166fbc32f308f6514c38bdb060))


### Performance Improvements

* **hip:** add software-pipelined WMMA prefill and HIP Graph decode for NemoChonk ([#217](https://github.com/defilantech/dluth/issues/217)) ([1545f76](https://github.com/defilantech/dluth/commit/1545f761325065a5e546f17db63cfdeb48c411be))
* **hip:** pack FP8 DSA cache, add WMMA indexer, and capture &gt;2K HIP Graphs for NemoChonk ([#218](https://github.com/defilantech/dluth/issues/218)) ([b6b1333](https://github.com/defilantech/dluth/commit/b6b1333db9e4024d2a8612d6862a8105578f6b57))

## [0.1.11](https://github.com/defilantech/dluth/compare/v0.1.10...v0.1.11) (2026-12-24)


### Features

* **muse_glimmer:** add Muse-Glimmer-1.5-30B inference, DFlash-2, NVFP4 KV, and ViT-G/14 on GB10 ([#199](https://github.com/defilantech/dluth/issues/199)) ([997b44d](https://github.com/defilantech/dluth/commit/997b44d21f1d5370b50b563ed1f4fe0ca81ef2b2))


### Bug Fixes

* **muse_glimmer:** normalize ATEM tool prefixes and add DFlash-2 ring rewind slack ([#203](https://github.com/defilantech/dluth/issues/203)) ([b7d7484](https://github.com/defilantech/dluth/commit/b7d7484eb3d51a5b90503f0fe0cc024ab4bc5d48))


### Performance Improvements

* **cuda:** optimize Muse-Glimmer GB10 prefill, decode, and TC attention ([#201](https://github.com/defilantech/dluth/issues/201)) ([062c392](https://github.com/defilantech/dluth/commit/062c392250f9a3b7724e6be7538850c311e930f6))
* **muse_glimmer:** add 32-row split-K decode, graphed top-k verify, and coalesced norm/quantize ([#202](https://github.com/defilantech/dluth/issues/202)) ([424c163](https://github.com/defilantech/dluth/commit/424c1637eaae405ab10ba051fe3fd23afb7178a5))

## [0.1.10](https://github.com/defilantech/dluth/compare/v0.1.9...v0.1.10) (2026-12-22)


### Performance Improvements

* **vision:** Tensor Core BF16 DeepSeek-V4.1 ViT and SHA-256 embedding cache ([#189](https://github.com/defilantech/dluth/issues/189)) ([fe9f070](https://github.com/defilantech/dluth/commit/fe9f070e5423069a7758193a97e29f3ec70f5b36)), closes [#187](https://github.com/defilantech/dluth/issues/187) [#188](https://github.com/defilantech/dluth/issues/188)

## [0.1.9](https://github.com/defilantech/dluth/compare/v0.1.8...v0.1.9) (2026-12-21)


### Features

* **deepseek_v41:** wire vision serving, rank-0 GPU ViT, and media prefix caching ([#186](https://github.com/defilantech/dluth/issues/186)) ([05504d2](https://github.com/defilantech/dluth/commit/05504d25228c5979d353d1c37b7f08398cf5000c))


### Performance Improvements

* **deepseek_v41:** bound snapshot memory and accelerate long-context prefill ([#184](https://github.com/defilantech/dluth/issues/184)) ([a762d59](https://github.com/defilantech/dluth/commit/a762d5906a1727aae101e5b48e8c62b41a439f79))

## [0.1.8](https://github.com/defilantech/dluth/compare/v0.1.7...v0.1.8) (2026-12-16)


### Bug Fixes

* **serve:** add multi-node DeepSeek prefix snapshots, queue keepalives, and cancelled live reuse ([#182](https://github.com/defilantech/dluth/issues/182)) ([19d55b4](https://github.com/defilantech/dluth/commit/19d55b49ea5549d0653e83df2a5c62ba740834e4))

## [0.1.7](https://github.com/defilantech/dluth/compare/v0.1.6...v0.1.7) (2026-12-16)


### Performance Improvements

* **deepseek_v41:** add CUDA Graphs, 1-round Gumbel-Max sampling, and coalesced B&lt;=8 MXFP4 MoE ([#181](https://github.com/defilantech/dluth/issues/181)) ([e097b16](https://github.com/defilantech/dluth/commit/e097b16914c12ac0db1ba4c14af9c40ca18edd16))
* **deepseek_v41:** add probabilistic DSpark sampling, mapped RDMA, and mxf8f6f4 B&lt;=8 kernels ([#179](https://github.com/defilantech/dluth/issues/179)) ([45adc9d](https://github.com/defilantech/dluth/commit/45adc9d93d4059c40cd0b73469ceb232b274a603))

## [0.1.6](https://github.com/defilantech/dluth/compare/v0.1.5...v0.1.6) (2026-12-16)


### Features

* **deepseek_v41:** add pure-Rust DeepSeek-V4.1-Flash with DSpark, ViT, and RoCE v2 ([#173](https://github.com/defilantech/dluth/issues/173)) ([25f3f89](https://github.com/defilantech/dluth/commit/25f3f8969b248f218a2f4758a7326c2b00b071d7))


### Performance Improvements

* **cuda:** 1,000+ tok/s B=2048 SMEM MoE, 24h FlashMQA, and pipelined BF16 RDMA prefill for DeepSeek-V4.1 ([#178](https://github.com/defilantech/dluth/issues/178)) ([7d00752](https://github.com/defilantech/dluth/commit/7d00752e665e5249e66eb6e550a3bc93e8ad1d68))
* **cuda:** hardware MXFP4xFP8 TC MoE, 64x64 TC GEMMs, BF16 TC FlashMQA, and 8 MiB RDMA prefill for DeepSeek-V4.1 ([#177](https://github.com/defilantech/dluth/issues/177)) ([b77f8c1](https://github.com/defilantech/dluth/commit/b77f8c12910a4056bd819d20e6a5158f5b07ca81))
* **cuda:** lossless BF16 512K context, TC indexer, and multi-node env for DeepSeek-V4.1 ([#176](https://github.com/defilantech/dluth/issues/176)) ([1e502a2](https://github.com/defilantech/dluth/commit/1e502a2bf9b9e5546846653931b7f4e9c99ddf74))
* **deepseek_v41:** optimize 3-node GB10 RoCE v2 decode, prefill, and boot ([#175](https://github.com/defilantech/dluth/issues/175)) ([f9e2748](https://github.com/defilantech/dluth/commit/f9e27489fc09da3e0ff3b2d79be70845f9d564d6))

## [0.1.5](https://github.com/defilantech/dluth/compare/v0.1.4...v0.1.5) (2026-12-11)


### Features

* **cuda:** implement batched multi-slot Qwen4 decode in step_batch_slots ([#166](https://github.com/defilantech/dluth/issues/166)) ([c5f3ba0](https://github.com/defilantech/dluth/commit/c5f3ba02779d4d4a5ce917c2e7a97763a0b50a6b))
* **model:** add multi-slot Qwen4 state, shared PLE tables, and CPU batched decode oracle ([#163](https://github.com/defilantech/dluth/issues/163)) ([dfbbef8](https://github.com/defilantech/dluth/commit/dfbbef8d1934976e45f4f40548b96c9465de2cbc))
* **serve:** add stepped multi-slot Qwen4 engine and concurrent HTTP scheduler ([#165](https://github.com/defilantech/dluth/issues/165)) ([a04ba81](https://github.com/defilantech/dluth/commit/a04ba8105a061624755ec038a16e32ee7f1420c7))
* **serve:** tune prefill/decode interleaving, idle-slot affinity, and multimodal batching ([#168](https://github.com/defilantech/dluth/issues/168)) ([a1409e3](https://github.com/defilantech/dluth/commit/a1409e3a6b6e8f0d274fddb0ffc9e2dcf8942658))


### Performance Improvements

* **cuda:** batch lm_head, fuse GDN/PLE, and capture multi-slot graphs ([#167](https://github.com/defilantech/dluth/issues/167)) ([56a0627](https://github.com/defilantech/dluth/commit/56a062704e6917f94aa8fed943d59a8519ae2ccd))


### Documentation

* **batching:** add GB10 continuous-batching benchmarks, docs, and manifest updates ([#169](https://github.com/defilantech/dluth/issues/169)) ([5f1e151](https://github.com/defilantech/dluth/commit/5f1e15129b5c48ea4349dd9cd006e68881277dd2))

## [0.1.4](https://github.com/defilantech/dluth/compare/v0.1.3...v0.1.4) (2026-12-11)


### Features

* **cuda:** add Qwen4 CUDA vision encoder and 3D mRoPE attention ([#152](https://github.com/defilantech/dluth/issues/152)) ([d949fe1](https://github.com/defilantech/dluth/commit/d949fe1946842c74b6bf701c30d7ac9edeb8920e))
* **model:** add Qwen4 vision config, weight validation, and CPU ViT reference ([#148](https://github.com/defilantech/dluth/issues/148)) ([3c3023f](https://github.com/defilantech/dluth/commit/3c3023f7d78a213a18462e66fa1edfe07a627c74))
* **qwen4:** add 3D interleaved mRoPE and multimodal CPU feed ([#149](https://github.com/defilantech/dluth/issues/149)) ([6f9e82e](https://github.com/defilantech/dluth/commit/6f9e82e8b35a6bf7656ff491c4f1c77f4e81d159))
* **qwen4:** add pure-Rust image preprocessing and CLI --image support ([#150](https://github.com/defilantech/dluth/issues/150)) ([b6c2dfe](https://github.com/defilantech/dluth/commit/b6c2dfe9e0c0ff38cd96d3885359e4f86c646367))
* **qwen4:** add video preprocessing, CLI flags, and chat-completions video support ([#155](https://github.com/defilantech/dluth/issues/155)) ([1d140de](https://github.com/defilantech/dluth/commit/1d140de3389aa0a66c2b4fd50249827edfdc141b))
* **serve:** add multimodal image_url chat completions and media-hashed prefix cache ([#153](https://github.com/defilantech/dluth/issues/153)) ([020853f](https://github.com/defilantech/dluth/commit/020853f5d599a8486ba74ac4d79ba323f8fa3720))


### Performance Improvements

* **cuda:** batch multimodal MTP prefill, add GB10 ffmpeg and multimodal docs ([#156](https://github.com/defilantech/dluth/issues/156)) ([c3d551e](https://github.com/defilantech/dluth/commit/c3d551eca40faf419828f714418e4b8a3e7180f0))
* **cuda:** keep CUDA graphs and grouped verify active after multimodal prefill ([#154](https://github.com/defilantech/dluth/issues/154)) ([b9f6572](https://github.com/defilantech/dluth/commit/b9f6572ad356817946c0425e3b75da7e66364a02))

## [0.1.3](https://github.com/defilantech/dluth/compare/v0.1.2...v0.1.3) (2026-12-10)


### Performance Improvements

* **cuda:** add 2-stage cp.async tiled moe_nvfp4 prefill MMA and register-resident quantizer ([#144](https://github.com/defilantech/dluth/issues/144)) ([384bfc9](https://github.com/defilantech/dluth/commit/384bfc9177d2dfec9d45bfd70a382ce5207a7594))
* **cuda:** add L2 swizzle + coalesced epilogue to bf16_tiles_g128 and vectorize bf16_pack ([#146](https://github.com/defilantech/dluth/issues/146)) ([a759e47](https://github.com/defilantech/dluth/commit/a759e471cd12ad30c359b967597612b05d7eaf91))
* **cuda:** add tensor-core QSA indexer scoring and parallel block compression ([#140](https://github.com/defilantech/dluth/issues/140)) ([896c75a](https://github.com/defilantech/dluth/commit/896c75ac5e3346cbac6277026d696204c7889be6))
* **cuda:** add tensor-core qsa_attend_gqa8_tc for GQA-8 sparse attention ([#147](https://github.com/defilantech/dluth/issues/147)) ([dd49a88](https://github.com/defilantech/dluth/commit/dd49a889d9a45d90202f47073dcc4b2eb7ce7b3f))
* **cuda:** add TF32 tensor-core gdn_chunk WY prefill and optimize GDN conv/split/norm ([#145](https://github.com/defilantech/dluth/issues/145)) ([c22216e](https://github.com/defilantech/dluth/commit/c22216e6f332f6196908d58cb7475d54145a12ff))
* **cuda:** fuse Hyper-Connections prefill up+sigmoid+mean and register-ring ple_conv_batch ([#141](https://github.com/defilantech/dluth/issues/141)) ([ad82f7e](https://github.com/defilantech/dluth/commit/ad82f7e1cdeec8dc516c11aab0080b4213c13e04))
* **cuda:** pipeline bf16_tiles_g128 with 2-stage cp.async and mma.sync ([#142](https://github.com/defilantech/dluth/issues/142)) ([e74f0b8](https://github.com/defilantech/dluth/commit/e74f0b87595ec0c3a5aae7c9e832278fbfeecc8e))

## [0.1.2](https://github.com/defilantech/dluth/compare/v0.1.1...v0.1.2) (2026-12-10)


### Bug Fixes

* **ci:** sync Cargo.lock for 0.1.1 and auto-update lockfile on Release Please PRs ([#132](https://github.com/defilantech/dluth/issues/132)) ([8bdd0b3](https://github.com/defilantech/dluth/commit/8bdd0b34529031227102c3c8a5bcb3d079a057e0))

## [0.1.1](https://github.com/defilantech/dluth/compare/v0.1.0...v0.1.1) (2026-12-10)


### Features

* a prompt's projections in two-value BF16 on the tensor cores ([#81](https://github.com/defilantech/dluth/issues/81)) ([f07fa8c](https://github.com/defilantech/dluth/commit/f07fa8cb854bdc858f3679483f3d634e73a6c843))
* attention's projections for a whole sweep on the tensor cores ([#74](https://github.com/defilantech/dluth/issues/74)) ([9e3c9fb](https://github.com/defilantech/dluth/commit/9e3c9fb4549e6e9b764a46bb46be96d8a5cb1178))
* attention's scores and weighted sums on the tensor cores ([#75](https://github.com/defilantech/dluth/issues/75)) ([3a1ba0f](https://github.com/defilantech/dluth/commit/3a1ba0ff87ee4d68b632bb47e3975c422c58bcda))
* **cli:** run Inkling 2 Mini; golden check of the real checkpoint ([#18](https://github.com/defilantech/dluth/issues/18)) ([3b6366f](https://github.com/defilantech/dluth/commit/3b6366fcfb076dd980322b518e31af123fb09b36))
* **core:** dtypes, host tensors, backend trait and CPU backend ([#2](https://github.com/defilantech/dluth/issues/2)) ([#10](https://github.com/defilantech/dluth/issues/10)) ([aac391c](https://github.com/defilantech/dluth/commit/aac391c80d4b30d9c85f33d5a055781f4bc35e21))
* **cuda:** ahead-of-time vecadd kernel, own driver bindings and a checked CUDA backend ([#11](https://github.com/defilantech/dluth/issues/11)) ([da87046](https://github.com/defilantech/dluth/commit/da870467eed4821c57d1846980ea0f8c4fe76084))
* **cuda:** BF16 matrix times a batch of vectors ([#22](https://github.com/defilantech/dluth/issues/22)) ([78864b6](https://github.com/defilantech/dluth/commit/78864b67e17982ac59ad5017ba621b310bd8caf9))
* **cuda:** every kernel timed by itself, and the time the host waits for the device ([#35](https://github.com/defilantech/dluth/issues/35)) ([49aae62](https://github.com/defilantech/dluth/commit/49aae62d5aec9c6e3d45531752820089e5c3eaf4))
* **cuda:** matrix products straight from 4-bit and 8-bit expert weights ([#23](https://github.com/defilantech/dluth/issues/23)) ([3e2895f](https://github.com/defilantech/dluth/commit/3e2895f6f11e15f00fdc96eac70a7f1e1cc62cb6))
* **cuda:** probe kernels that measure the machine ([#21](https://github.com/defilantech/dluth/issues/21)) ([d70d90a](https://github.com/defilantech/dluth/commit/d70d90a4d0c911d09741bb3e5118059063255f6e))
* **cuda:** Qwen4 Hyper-Connections, Gated DeltaNet and BF16 MoE kernels ([#97](https://github.com/defilantech/dluth/issues/97)) ([586c723](https://github.com/defilantech/dluth/commit/586c723ab0c0ddefcdd7e4fccea23b4651f9625d))
* **cuda:** Qwen4 sparse attention with a paged BF16 key and value store ([#98](https://github.com/defilantech/dluth/issues/98)) ([4429aa3](https://github.com/defilantech/dluth/commit/4429aa3feb5cb27af685873b0f0be619ee6102b0))
* **cuda:** several positions per sweep of the weights on the device ([#30](https://github.com/defilantech/dluth/issues/30)) ([a2d560d](https://github.com/defilantech/dluth/commit/a2d560daf9ea989caa39963fb50a8193c8ec0ca4))
* **cuda:** the Inkling model with every value on the device ([#27](https://github.com/defilantech/dluth/issues/27)) ([b88a966](https://github.com/defilantech/dluth/commit/b88a966ad97d03753eece5df2a2ec4b68cafae85))
* **cuda:** the Inkling model's matrix products on the GPU ([#25](https://github.com/defilantech/dluth/issues/25)) ([eb6ed09](https://github.com/defilantech/dluth/commit/eb6ed09f25e14601da29e4e57d140d8c90fd9289))
* **cuda:** the whole Qwen4 pass on the GPU with a bounded-RSS PLE reader ([#99](https://github.com/defilantech/dluth/issues/99)) ([94ada46](https://github.com/defilantech/dluth/commit/94ada466a6821f4ed60cae50f9ffff7e7794de1e))
* dluth measure, and Dlúth measured against a baseline on the GB10 by one method ([#70](https://github.com/defilantech/dluth/issues/70)) ([ffd65ae](https://github.com/defilantech/dluth/commit/ffd65aefe295cd4b7dcd0e0e41430a416329df30))
* **kernels:** CPU reference operations ([#6](https://github.com/defilantech/dluth/issues/6)) ([b8895ac](https://github.com/defilantech/dluth/commit/b8895ac0db2b002c6a340db2d77b954316eb2b38))
* **kernels:** CPU reference operations for the Inkling model ([#15](https://github.com/defilantech/dluth/issues/15)) ([e8dec70](https://github.com/defilantech/dluth/commit/e8dec709e0a284493326a15e5dea6682a29b48c1))
* **kernels:** decode 4-bit and 8-bit block-scaled weights (NVFP4, MXFP8) ([#12](https://github.com/defilantech/dluth/issues/12)) ([ee82fb0](https://github.com/defilantech/dluth/commit/ee82fb05fe5d077f8019317930a1adccf4126021))
* **model:** byte-level BPE tokenizer driven by tokenizer.json ([#5](https://github.com/defilantech/dluth/issues/5)) ([760ec78](https://github.com/defilantech/dluth/commit/760ec780a4bfbd96d9771f97c3333eb85c838476))
* **model:** guessed tokens checked in one sweep, and undone when wrong ([#31](https://github.com/defilantech/dluth/issues/31)) ([7ff6e8c](https://github.com/defilantech/dluth/commit/7ff6e8c54682bb49ce5a82ab4bf75bb858114b99))
* **model:** in-house safetensors reader with strict header validation ([#3](https://github.com/defilantech/dluth/issues/3)) ([2825cd6](https://github.com/defilantech/dluth/commit/2825cd637ea4710649a20daa1e533bef28ed7973))
* **model:** Inkling configuration and strict weight validation ([#14](https://github.com/defilantech/dluth/issues/14)) ([57c79dd](https://github.com/defilantech/dluth/commit/57c79dd0a51edf4fbcf81f14731ee626c99a7d48))
* **model:** Inkling CPU reference forward pass ([#17](https://github.com/defilantech/dluth/issues/17)) ([46360eb](https://github.com/defilantech/dluth/commit/46360ebcebdbb24d72dd04806dc6353d7439c724))
* **model:** Qwen3 CPU reference forward pass, greedy generation and the dluth CLI ([#7](https://github.com/defilantech/dluth/issues/7)) ([5cf52f2](https://github.com/defilantech/dluth/commit/5cf52f248da67d5c56838769085f99b07fbfd02e))
* **model:** sharded weights and strict Qwen3 dense config validation ([#4](https://github.com/defilantech/dluth/issues/4)) ([9a31c4a](https://github.com/defilantech/dluth/commit/9a31c4a138d030e142f93fdd8f6e8957b7c44585))
* **model:** the operations take a batch of consecutive positions ([#29](https://github.com/defilantech/dluth/issues/29)) ([6a8c2a1](https://github.com/defilantech/dluth/commit/6a8c2a170a71b3507dc2120d0f7e8769515cac52))
* **model:** whole-piece tokenizer option and the Inkling single-turn prompt ([#13](https://github.com/defilantech/dluth/issues/13)) ([dcf64d8](https://github.com/defilantech/dluth/commit/dcf64d832b5e9b5a3b953c5f48115fc71c5db4ff))
* prompts read in wide sweeps, with the experts on the tensor cores ([#72](https://github.com/defilantech/dluth/issues/72)) ([bef1add](https://github.com/defilantech/dluth/commit/bef1add05aa8def151660cd2da15807333cd4eb3))
* **qwen4:** add 256K hardening, chunked WY prefill, and batched sweeps ([#104](https://github.com/defilantech/dluth/issues/104)) ([601aaa2](https://github.com/defilantech/dluth/commit/601aaa2aafbd46ab13a3dab26a84502b0678583e)), closes [#92](https://github.com/defilantech/dluth/issues/92)
* **qwen4:** add built-in MTP speculative decoding and device rollback ([#106](https://github.com/defilantech/dluth/issues/106)) ([6b37801](https://github.com/defilantech/dluth/commit/6b37801c69c3335c7b9add37ec8bd3c8d41013e1))
* **qwen4:** add DFlash2 block-diffusion drafter and grouped NVFP4 verify ([#108](https://github.com/defilantech/dluth/issues/108)) ([9600eae](https://github.com/defilantech/dluth/commit/9600eae42ce04dfbfc18a2bdd8e0d008ad19e80d)), closes [#46](https://github.com/defilantech/dluth/issues/46)
* **qwen4:** config, weight validation and chat encoding ([#94](https://github.com/defilantech/dluth/issues/94)) ([8221c68](https://github.com/defilantech/dluth/commit/8221c685b79539bff686b57c7e7d3857980bf169))
* **qwen4:** CPU reference kernels for hyper-connections, PLE, GDN and QSA ([#95](https://github.com/defilantech/dluth/issues/95)) ([77a8704](https://github.com/defilantech/dluth/commit/77a87043f71c21a1f9883b2633590800ab79f7fc))
* **qwen4:** support ModelOpt NVFP4 experts, resident FP8 PLE, and GPU routing ([#103](https://github.com/defilantech/dluth/issues/103)) ([7615bd5](https://github.com/defilantech/dluth/commit/7615bd5f644593a5ad43217ec0e7a0c3c4de32f5)), closes [#93](https://github.com/defilantech/dluth/issues/93)
* **qwen4:** the CPU forward pass, Qwen4Ops and dluth generate ([#96](https://github.com/defilantech/dluth/issues/96)) ([06564b4](https://github.com/defilantech/dluth/commit/06564b402296b32fbeb49f6465672d5c5691c2ac))
* **serve:** a /metrics endpoint in the Prometheus text format ([#117](https://github.com/defilantech/dluth/issues/117)) ([85aa973](https://github.com/defilantech/dluth/commit/85aa973aef94292091ebf8daeb041e6c1c7ee09a))
* **serve:** a chat-completions server, on the CPU and from the GPU ([#32](https://github.com/defilantech/dluth/issues/32)) ([d1b1480](https://github.com/defilantech/dluth/commit/d1b1480563418ab48eb142828983be582e10ff14))
* **serve:** add presence_penalty, thinking_budget, and length-cutoff live prefix reuse ([#123](https://github.com/defilantech/dluth/issues/123)) ([8c0a998](https://github.com/defilantech/dluth/commit/8c0a998af685ed663eb46738ea0fc7f32010147e))
* **serve:** add Qwen4 tool calling to chat completions ([#111](https://github.com/defilantech/dluth/issues/111)) ([a8d2dd2](https://github.com/defilantech/dluth/commit/a8d2dd26ef26fc4ad43da4413bb0f0603b20e507))
* **serve:** an idle endpoint and a graceful drain on SIGTERM and SIGINT ([#122](https://github.com/defilantech/dluth/issues/122)) ([a71997d](https://github.com/defilantech/dluth/commit/a71997d2b64e4f98fe2d52e07f4b6dd87a32dddc))
* **serve:** report reasoning_tokens, fix test flake, and pin workflows ([#119](https://github.com/defilantech/dluth/issues/119)) ([8edefb4](https://github.com/defilantech/dluth/commit/8edefb4e324c66bbb7129137bfddaf1c022effb2))
* **serve:** serve Qwen4-35B-A3B with &lt;think&gt; channel parsing and GB10 benchmark ([#91](https://github.com/defilantech/dluth/issues/91)) ([#102](https://github.com/defilantech/dluth/issues/102)) ([f464994](https://github.com/defilantech/dluth/commit/f464994a3d7f66c4073d4d4717a8c5dd574de8a1))
* the model's draft head as the guesser, on the CPU, on the device and in the server ([#34](https://github.com/defilantech/dluth/issues/34)) ([f8fdebc](https://github.com/defilantech/dluth/commit/f8fdebcc61a0578a5d65052edfbdf8825d0c9e94))


### Bug Fixes

* **serve:** cancel prefill on disconnect, emit SSE keepalives, and cache partial prefills ([#116](https://github.com/defilantech/dluth/issues/116)) ([ee35ba0](https://github.com/defilantech/dluth/commit/ee35ba04f5f6f9cad1be4b8df04833e8ec521742)), closes [#114](https://github.com/defilantech/dluth/issues/114) [#115](https://github.com/defilantech/dluth/issues/115)
* **serve:** coerce Python bool/null tool params and reset presence_penalty at &lt;/think&gt; ([#124](https://github.com/defilantech/dluth/issues/124)) ([eb5d37d](https://github.com/defilantech/dluth/commit/eb5d37dd7fff5cc15f906b42c5ba76c7c3ce281b))
* the draft head's local layers see only their window ([#71](https://github.com/defilantech/dluth/issues/71)) ([a0c96fa](https://github.com/defilantech/dluth/commit/a0c96faf83af168312c54dd1b4636dcb317b4ca8))


### Performance Improvements

* **cuda:** a fused blend, warp sums, a kernel for short wide matrices, a shared value sum ([#33](https://github.com/defilantech/dluth/issues/33)) ([3ffc0ba](https://github.com/defilantech/dluth/commit/3ffc0ba49c6cd064de3f006633b14cbf24c1ac71))
* **cuda:** add 128-vector BF16 MMA, GQA attention, 512-tok sweeps, and overlapped boot ([#110](https://github.com/defilantech/dluth/issues/110)) ([ccb58fe](https://github.com/defilantech/dluth/commit/ccb58fe4f866d6216c658b62bdc3cb1b7d1fa0ad))
* **cuda:** add sm_121a NVFP4 MMA, FlashDecoding QSA, and BF16 mixers ([#105](https://github.com/defilantech/dluth/issues/105)) ([1c1d4e0](https://github.com/defilantech/dluth/commit/1c1d4e080b3a6e5951d204e471e4063109e68c66))
* **cuda:** add split-K GQA FlashDecoding attention for DFlash2 ([#126](https://github.com/defilantech/dluth/issues/126)) ([54649fe](https://github.com/defilantech/dluth/commit/54649fee2dc6406cdc0380a9e3150025aec97837))
* **cuda:** fuse Qwen4 decode kernels and add CUDA Graph replay ([#107](https://github.com/defilantech/dluth/issues/107)) ([21bda70](https://github.com/defilantech/dluth/commit/21bda702de434026b9e97b50a20b860a9e6e9e29))
* **cuda:** one fused attention launch per wide sweep ([#82](https://github.com/defilantech/dluth/issues/82)) ([4a4d603](https://github.com/defilantech/dluth/commit/4a4d603f47efc2a67d8ecdf1775d00a0a89816e0))
* **cuda:** one host copy per expert step; the query-input products as one ([#28](https://github.com/defilantech/dluth/issues/28)) ([bca343b](https://github.com/defilantech/dluth/commit/bca343bdc9547447358088e1694d2d7d1e07ee7a))
* **cuda:** optimize BF16 shared MoE and NVFP4 MoE verify kernels ([#128](https://github.com/defilantech/dluth/issues/128)) ([8703dc4](https://github.com/defilantech/dluth/commit/8703dc4ffc14b266a1354b222191a8fb43a681c0))
* **cuda:** optimize Hyper-Connections kernels and add wide matmat_bf16_r2 ([#129](https://github.com/defilantech/dluth/issues/129)) ([79c2f62](https://github.com/defilantech/dluth/commit/79c2f628ea1671e56f6a6d5481b5c15eb13acdfc))
* **cuda:** parallelize Qwen4 boot and fuse prefill and verify kernels ([#109](https://github.com/defilantech/dluth/issues/109)) ([7047e1c](https://github.com/defilantech/dluth/commit/7047e1cb16da8187b750c51b34cb92ef23416985))
* **cuda:** replace GDN verify checkpoints with compact delta-rule replay ([#127](https://github.com/defilantech/dluth/issues/127)) ([df89acd](https://github.com/defilantech/dluth/commit/df89acd205520927ccfff7336cebb1666bfde81c))
* **qwen4:** add top-k defaults, live-sequence reuse, and GPU verify top-k ([#118](https://github.com/defilantech/dluth/issues/118)) ([0aea332](https://github.com/defilantech/dluth/commit/0aea3324c9c151afbeb61e8711b3a066e09594e3))
* **qwen4:** apply presence_penalty on GPU in verify top-k and DFlash2 ([#125](https://github.com/defilantech/dluth/issues/125)) ([5447d67](https://github.com/defilantech/dluth/commit/5447d6703198c8b8595a992a7657f1e3a0bc695c))
* **serve:** add budgeted LRU multi-prefix cache for Qwen4 ([#112](https://github.com/defilantech/dluth/issues/112)) ([72404bc](https://github.com/defilantech/dluth/commit/72404bcb87fa91f60918c9fb3f82c016032d7945))


### Documentation

* a mark for Dlúth, and the README header ([#36](https://github.com/defilantech/dluth/issues/36)) ([0029447](https://github.com/defilantech/dluth/commit/0029447885ccb69abff6bba13fa73b33bea43463))
* add AGENTS.md as the conventions entry point ([#101](https://github.com/defilantech/dluth/issues/101)) ([6b4e293](https://github.com/defilantech/dluth/commit/6b4e2934c930440abe6da43958b9e3b31fd86a10))
* describe later-milestone pieces in the future tense; set rust-version ([66c408c](https://github.com/defilantech/dluth/commit/66c408c22b1f0b452b81b22a9de31b8f61e1da4f))
* document adding a model ([#73](https://github.com/defilantech/dluth/issues/73)) ([1d2bf25](https://github.com/defilantech/dluth/commit/1d2bf25150377c0c48da1958ac8ee263a9a307bb))
* how a change reaches main ([#42](https://github.com/defilantech/dluth/issues/42)) ([047e564](https://github.com/defilantech/dluth/commit/047e56424a2245d0f1bf3c06af539e72045ca72a))
* README status with the second model ([#19](https://github.com/defilantech/dluth/issues/19)) ([d53052c](https://github.com/defilantech/dluth/commit/d53052c74526c6a7a1e54190013b336462fbdb2e))
* serving under LLMKube's generic runtime, with a Dockerfile and a sample manifest ([#37](https://github.com/defilantech/dluth/issues/37)) ([5e7faa6](https://github.com/defilantech/dluth/commit/5e7faa6a03fba76fa85e520e2517c56f708f5cd7))
* the LLMKube sample has run in a cluster ([#40](https://github.com/defilantech/dluth/issues/40)) ([be56fd6](https://github.com/defilantech/dluth/commit/be56fd6d7b3140b02f81e25d192642af25b6b668))
* the LLMKube sample points at the published image ([#39](https://github.com/defilantech/dluth/issues/39)) ([bb6d68f](https://github.com/defilantech/dluth/commit/bb6d68f50cb428d7e080b4b5ccb3b0884cfdc3f6))
