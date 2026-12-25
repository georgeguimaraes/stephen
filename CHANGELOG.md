# Changelog

## [2.0.1](https://github.com/georgeguimaraes/stephen/compare/v2.0.0...v2.0.1) (2026-12-25)


### Miscellaneous

* **deps:** bump amannn/action-semantic-pull-request ([#33](https://github.com/georgeguimaraes/stephen/issues/33)) ([3b272a9](https://github.com/georgeguimaraes/stephen/commit/3b272a9b8d103a16bc7c2a37ceb26df3a1b07d35))
* **deps:** bump georgeguimaraes/workflows/.github/workflows/on-release-published.yml ([#36](https://github.com/georgeguimaraes/stephen/issues/36)) ([169ad73](https://github.com/georgeguimaraes/stephen/commit/169ad73b8c04f2cf53b0ad1eabe5f908b9079752))
* **deps:** bump googleapis/release-please-action from 5.0.0 to 5.0.3 ([#39](https://github.com/georgeguimaraes/stephen/issues/39)) ([1ae1a3a](https://github.com/georgeguimaraes/stephen/commit/1ae1a3a425ba30dbfb8cbd5f2498e0c172fe061a))
* **deps:** Update dependencies and build XLA with Clang ([51c0236](https://github.com/georgeguimaraes/stephen/commit/51c0236828fa5ff6656affbebe96cac901f3fe14))

## [2.0.0](https://github.com/georgeguimaraes/stephen/compare/v1.0.2...v2.0.0) (2026-11-25)


### ⚠ BREAKING CHANGES

* document embeddings no longer include punctuation tokens by default. Rebuild indexes, or pass skip_punctuation?: false to keep the 1.x behavior for punctuation.
* query and document embeddings change. Rebuild every index that Stephen 1.0.x built.

### Bug Fixes

* Encode queries and documents like reference ColBERT ([2eeb668](https://github.com/georgeguimaraes/stephen/commit/2eeb66845b6524eb1ed26ee7a35d6ce08db1b304))
* Skip punctuation in document embeddings by default ([7b148c5](https://github.com/georgeguimaraes/stephen/commit/7b148c5206260988f01d949b947417b6b4d4720a))


### Tests

* Update the stale encoder expectations ([7b2adb2](https://github.com/georgeguimaraes/stephen/commit/7b2adb2ddc68ba30ad6e6251833d4a9e6a29ed30))

## [1.0.2](https://github.com/georgeguimaraes/stephen/compare/v1.0.1...v1.0.2) (2026-11-24)


### Miscellaneous

* **ci:** Pin georgeguimaraes/workflows to v1.0.1 ([2f3ca7c](https://github.com/georgeguimaraes/stephen/commit/2f3ca7c004d3f1cfd05bdcbe733562a4c333972c))
* **ci:** Pin GitHub Actions to commit SHAs ([008e496](https://github.com/georgeguimaraes/stephen/commit/008e4963535d7d7b099130e6c3f64f1f4c938067))
* **ci:** Publish to Hex with a workload identity instead of an API key ([95c0ac8](https://github.com/georgeguimaraes/stephen/commit/95c0ac879f663b2735ffaccf2d5c562350ff653c))
* **deps:** Bump all dependencies ([bf81fdc](https://github.com/georgeguimaraes/stephen/commit/bf81fdc4626ba931a8e9218369a9d50a1c89d80f))
* **deps:** bump hnswlib from 0.1.7 to 0.1.10 ([#27](https://github.com/georgeguimaraes/stephen/issues/27)) ([43a5271](https://github.com/georgeguimaraes/stephen/commit/43a5271d733d5582b30cbdb9c7c3419093c8216d))
* **deps:** bump text_chunker from 0.7.0 to 1.0.1 ([#28](https://github.com/georgeguimaraes/stephen/issues/28)) ([96651f7](https://github.com/georgeguimaraes/stephen/commit/96651f76b2b85995f5556411c29df367423ea5e0))
* **deps:** drop the orphaned progress_bar and decimal lock entries ([e5898e9](https://github.com/georgeguimaraes/stephen/commit/e5898e95c1b04d58180afc9de19e5b0f49415b3a))
* Pin Dependabot commit prefix to chore(deps) ([d807dac](https://github.com/georgeguimaraes/stephen/commit/d807dac5392e36875802fd28f91014a47808e89f))


### Documentation

* Point the install snippet at the current release ([b56280f](https://github.com/georgeguimaraes/stephen/commit/b56280f24b753e95a7bd56fe1884ac47413b1c4e))

## [1.0.1](https://github.com/georgeguimaraes/stephen/compare/v1.0.0...v1.0.1) (2026-09-15)


### Bug Fixes

* **ci:** chain hex-publish in release-please workflow ([57a81d5](https://github.com/georgeguimaraes/stephen/commit/57a81d504ae2f398881fd42f10fca6caeb4863d9))
* Shrink the default chunk overlap for small chunk sizes, allow nx 1.0, bump deps ([#24](https://github.com/georgeguimaraes/stephen/issues/24)) ([f79698f](https://github.com/georgeguimaraes/stephen/commit/f79698fe219a7a6b7113c7231c7a5c49261ac522))


### Miscellaneous

* add dependabot config ([c036fed](https://github.com/georgeguimaraes/stephen/commit/c036fed57a4cdabe0b6fc126f1cc4ad3880e526a))
* **deps-dev:** bump credo from 1.7.15 to 1.7.16 ([#10](https://github.com/georgeguimaraes/stephen/issues/10)) ([6727f25](https://github.com/georgeguimaraes/stephen/commit/6727f25c96f2576d2364c9d1d981ecd794edb959))
* **deps-dev:** bump credo from 1.7.16 to 1.7.17 ([#12](https://github.com/georgeguimaraes/stephen/issues/12)) ([e98a960](https://github.com/georgeguimaraes/stephen/commit/e98a9600f088b81a281b2cdc59e8043cd2660474))
* **deps-dev:** bump credo from 1.7.17 to 1.7.18 ([#14](https://github.com/georgeguimaraes/stephen/issues/14)) ([cb1818b](https://github.com/georgeguimaraes/stephen/commit/cb1818b1ce7a3effa2a7ab7eedda5256ff77822e))
* **deps-dev:** bump ex_doc from 0.39.3 to 0.40.0 ([#8](https://github.com/georgeguimaraes/stephen/issues/8)) ([8a40303](https://github.com/georgeguimaraes/stephen/commit/8a403037d4ca7fbebfefa08e57eb6ee6a298e3f7))
* **deps-dev:** bump ex_doc from 0.40.0 to 0.40.1 ([#11](https://github.com/georgeguimaraes/stephen/issues/11)) ([63bcb6d](https://github.com/georgeguimaraes/stephen/commit/63bcb6d11429cd9ad00e7328fc1165b3049e8ed7))
* **deps:** bump actions/cache from 3 to 5 ([#3](https://github.com/georgeguimaraes/stephen/issues/3)) ([ed612d4](https://github.com/georgeguimaraes/stephen/commit/ed612d4e4d735f5783759e038a4bf1d50e674fed))
* **deps:** bump actions/checkout from 4 to 6 ([#5](https://github.com/georgeguimaraes/stephen/issues/5)) ([deb9650](https://github.com/georgeguimaraes/stephen/commit/deb9650084241699afb03521e0284cdccc99b344))
* **deps:** bump amannn/action-semantic-pull-request from 5 to 6 ([#4](https://github.com/georgeguimaraes/stephen/issues/4)) ([6da93ce](https://github.com/georgeguimaraes/stephen/commit/6da93ce92efc865f9f0bbcde6344a868e00c4d3e))
* **deps:** bump googleapis/release-please-action from 4 to 5 ([#15](https://github.com/georgeguimaraes/stephen/issues/15)) ([f82dfd9](https://github.com/georgeguimaraes/stephen/commit/f82dfd9ef83216df6799f7353e779f9c85aaeec1))
* **deps:** bump hnswlib from 0.1.6 to 0.1.7 ([#6](https://github.com/georgeguimaraes/stephen/issues/6)) ([fdbabdb](https://github.com/georgeguimaraes/stephen/commit/fdbabdb935ae85971e331c82da9ba6087c57f40f))
* **deps:** bump scholar from 0.4.0 to 0.4.1 ([#9](https://github.com/georgeguimaraes/stephen/issues/9)) ([b0631d0](https://github.com/georgeguimaraes/stephen/commit/b0631d02a08f6830fdb0e7a8a267d7792c161dc6))
* **deps:** bump text_chunker from 0.5.2 to 0.6.0 ([#7](https://github.com/georgeguimaraes/stephen/issues/7)) ([2570abc](https://github.com/georgeguimaraes/stephen/commit/2570abc4504f7ecd2dad4316e2b024bdb772a089))
* **deps:** bump text_chunker from 0.6.0 to 0.6.1 ([#13](https://github.com/georgeguimaraes/stephen/issues/13)) ([0f221c4](https://github.com/georgeguimaraes/stephen/commit/0f221c4ae85c6b7c399ecd9e6f900febef59c50f))
* remove unused on-release workflow ([0a7f9b5](https://github.com/georgeguimaraes/stephen/commit/0a7f9b50e34e1c6e9671733332cdb9c34bf23235))
* simplify dependabot config ([5ef0edf](https://github.com/georgeguimaraes/stephen/commit/5ef0edfab3187b2230771c5cf7ad4464b07fdf6c))
* sync release-please config with arcana ([f7b7d11](https://github.com/georgeguimaraes/stephen/commit/f7b7d119815c112cf46c38933f2bd085ad6f02c5))


### Documentation

* add guides for reranking, PRF, and explain ([957b9d3](https://github.com/georgeguimaraes/stephen/commit/957b9d3e130ab70f5ba951595bdb6d831f2692ac))


### Code Refactoring

* alias nested modules per credo suggestions ([77c83b5](https://github.com/georgeguimaraes/stephen/commit/77c83b5c07172bc6defca75b0c0364af98673071))
* **ci:** use release-please for GitHub releases ([3be4810](https://github.com/georgeguimaraes/stephen/commit/3be4810121be2e4a657f1ace871d98c14e253b74))
* **ci:** use shared workflows from georgeguimaraes/workflows ([27b0feb](https://github.com/georgeguimaraes/stephen/commit/27b0febc625a0c87b19fe6ceaad7539f973d7d7f))
* **compression:** use native Nx u2/u4 types for 2-bit and 4-bit quantization ([ced7cab](https://github.com/georgeguimaraes/stephen/commit/ced7cab77030556ffcc88c20a7f2e149ab7f7a93))
* fix credo issues ([9960eff](https://github.com/georgeguimaraes/stephen/commit/9960eff065db8cda2eec4bece4c6f5a05902511b))

## 1.0.0 (2026-01-12)


### Features

* add ColBERTv2 features: query padding, batch encoding, compression, PLAID ([20ce59b](https://github.com/georgeguimaraes/stephen/commit/20ce59b81eea986c0c1f2802994a3c827db6daf0))
* add KMeans module and index delete/update operations ([40e5793](https://github.com/georgeguimaraes/stephen/commit/40e57936d7f75e397ee3d2ba9e40194f4de1f853))
* add multi-vector batch query support ([32398b2](https://github.com/georgeguimaraes/stephen/commit/32398b2e10e38be1df7cfcebb2b578a9c71cc8d8))
* add multi-vector query fusion functions ([c61d30d](https://github.com/georgeguimaraes/stephen/commit/c61d30d5d4be54bc1fd8904a6140242b1ef31d80))
* add official ColBERT model loading support ([a4ef306](https://github.com/georgeguimaraes/stephen/commit/a4ef306fc9971773933e36becd4359f1a3a979b3))
* add pseudo-relevance feedback (PRF) for query expansion ([847bcc1](https://github.com/georgeguimaraes/stephen/commit/847bcc19320d134a28151f42d10a41daf003d0da))
* add query-document visualization for debugging ([5acbcd8](https://github.com/georgeguimaraes/stephen/commit/5acbcd8b9488035e8fd529d9956b08555b60f4a6))
* add rerank_texts for index-free reranking ([5594f67](https://github.com/georgeguimaraes/stephen/commit/5594f676ac5d065ee08062223b704f29e13b5891))
* add score normalization functions ([f1da0bd](https://github.com/georgeguimaraes/stephen/commit/f1da0bd312a6f8f3412ad5e2002b29446737ea4c))
* auto-detect ColBERT base model type from config.json ([7e88942](https://github.com/georgeguimaraes/stephen/commit/7e88942377d98db1ee1c7dab423c68d2f884e583))
* complete Phase 3 with Python ColBERT feature parity ([b80abfb](https://github.com/georgeguimaraes/stephen/commit/b80abfbcf36ae90714fca53478651f03137baaf0))
* implement ColBERT-style neural retrieval library ([e055b22](https://github.com/georgeguimaraes/stephen/commit/e055b22b01076c1a16e10aad459e961b1c35c68c))


### Bug Fixes

* correct type specs and configure EXLA for tests ([6f887c8](https://github.com/georgeguimaraes/stephen/commit/6f887c8e65c652880f08e7648f608ced86c1770e))
* remove unsupported Electra from model_type mapping ([2a5e658](https://github.com/georgeguimaraes/stephen/commit/2a5e6588f92addd323688f1c89d88905be81547b))
