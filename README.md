# GxETransNet
an end-to-end dual-modal deep learning framework based on the Transformer and attention mechanisms for cotton G×E phenotype prediction
## Table of Contents
- [Project Introduction](#Project-Introduction)
- [Environment Requirements](#Environment-Requirements)
- [Repository File Structure](#Repository-File-Structure)
- [Running Experiments](#Running-Experiments)
- [Data Availability](#Data-Availability)
- [Citation](#Citation)
- [Contact](#Contact)
## Project Introduction
This work constructs a deep learning model named GxETransNet, which takes one-hot encoded genotype matrix and environmental data as two input branches. The model effectively extracts genotype-by-environment interaction signals and enables phenotypic prediction of cotton in new environments.
## Environment Requirements
```
python >=3.8
torch>=1.13.0
numpy>=1.23.0
pandas>=1.5.0
scipy>=1.9.0
scikit-learn>=1.1.0
openpyxl>=3.0.10
shap>=0.41.0
matplotlib>=3.6.0
```
### Installing Dependencies
```bash
pip install torch numpy pandas scipy scikit-learn openpyxl shap matplotlib 

```
## Repository File Structure
```
├── data_loader.py         # Genotype, phenotype and environmental data loading and preprocessing
├── evaluate.py            # Model evaluation, metric calculation and result statistics
├── model.py               # Core GxETransNet network definition
├── run_experiment.py      # Entry script to run full training and evaluation pipeline
├── shap_analysis.py       # Model interpretability analysis
├── train.py               # Main training script
├── requirements.txt       # Environment dependency list
└── .gitignore             # Ignore redundant cache & weight files
```
## Running Experiments
```bash
# Run only for specific traits
python run_experiment.py --traits FL --models gxetransnet --chunk_size 43512 --finetune_epochs 30 --batch_size_finetune 64 --env_dropout 0.1 --skip_baselines
# Run only SHAP analysis
python run_experiment.py --traits FL --models gxetransnet --chunk_size 43512 --finetune_epochs 30 --batch_size_finetune 64 --env_dropout 0.1 --skip_baselines --run_shap --shap_fold 0 --shap_n_background 50 --shap_n_explain 100 --shap_top_k 100 --shap_chunk_id 0
```
## Data Availability
No complete raw dataset is uploaded to this repository.Demo data are available from the corresponding author on reasonable request.

## Citation
If this code or method is helpful for your research, please cite our paper after acceptance:
```
[Citation information will be updated once the manuscript is published]
```
## Contact
Email: duxiongming@caas.cn
