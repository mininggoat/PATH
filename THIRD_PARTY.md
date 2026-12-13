# Third-party notices

The original PATH implementation is licensed under the [Apache License 2.0](LICENSE). The following components retain their upstream notices and licenses.

## Time-MoE

PATH bundles three files from the [Time-MoE repository](https://github.com/Time-MoE/Time-MoE). The [upstream model code](https://github.com/Time-MoE/Time-MoE/tree/main/time_moe/models) is packaged in [path_forecasting/vendor](path_forecasting/vendor/) as `configuration_time_moe.py`, `modeling_time_moe.py` and `ts_generation_mixin.py`. Each file includes a source notice. PATH provides a separate [forecasting wrapper](path_forecasting/backbone.py).

The [upstream license](https://github.com/Time-MoE/Time-MoE/blob/main/LICENSE) is Apache-2.0. A copy of the license terms is included in [LICENSE](LICENSE). The upstream copyright notice reads

> Copyright (c) 2023 Salesforce, Inc.  
> All rights reserved.

Xiaoming Shi et al., [Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts](https://openreview.net/forum?id=e1wDDFmlVu), ICLR 2025.

## UniTS

The [bundled imputer](path_forecasting/vendor/UniTS.py) comes from the [UniTS repository](https://github.com/mims-harvard/UniTS). A [local copy](path_forecasting/vendor/UniTS.LICENSE) of the [upstream MIT license](https://github.com/mims-harvard/UniTS/blob/main/LICENSE) includes the copyright notice.

Shanghua Gao et al., [UniTS: A Unified Multi-Task Time Series Model](https://arxiv.org/abs/2403.00131), NeurIPS 2024.

## SAITS and dependencies

The [original SAITS repository](https://github.com/WenjieDu/SAITS) provides the reference implementation under the [MIT license](https://github.com/WenjieDu/SAITS/blob/main/LICENSE). PATH uses the [PyPOTS](https://github.com/WenjieDu/PyPOTS) implementation of `BackboneSAITS`, imported at runtime by the [imputer interface](path_forecasting/models.py#L29-L59). PyPOTS is distributed under the [BSD 3-Clause license](https://github.com/WenjieDu/PyPOTS/blob/main/LICENSE). Other [dependencies](requirements.txt) retain their respective licenses.

Wenjie Du, David Côté and Yan Liu, [SAITS: Self-Attention-based Imputation for Time Series](https://arxiv.org/abs/2202.08516), Expert Systems with Applications, 2023.

## ETT-small

The four CSV files are available in the [ETT-small subfolder](https://drive.google.com/drive/folders/1RCP-yXzl8hMUhpGL5364CiwNsGohN2BY) of [time_moe_test_datasets on Google Drive](https://drive.google.com/drive/folders/1KjnAYr9X3D-jyJpo4yM7Giyq5V1Hga_7). The [README](README.md#1-prepare-ett-small) provides individual download links. The [SHA-256 checksums](configs/datasets.json) identify the files used in the experiments.

PATH does not redistribute the CSV files. The ETT-small dataset is distributed under [Creative Commons Attribution-NoDerivatives 4.0 International](https://creativecommons.org/licenses/by-nd/4.0/).

Haoyi Zhou et al., [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/17325), AAAI 2021.
