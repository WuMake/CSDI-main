# CSDI
This is the github repository for the NeurIPS 2021 paper "[CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation](https://arxiv.org/abs/2107.03502)".

## Requirement

Please install the packages in requirements.txt

## Preparation
### Download the healthcare dataset 
```shell
python download.py physio
```
### Download the air quality dataset 
```shell
python download.py pm25
```

### Download the elecricity dataset 
Please put files in [GoogleDrive](https://drive.google.com/drive/folders/1krZQofLdeQrzunuKkLXy8L_kMzQrVFI_?usp=drive_link) to the "data" folder.

## Experiments 

### training and imputation for the healthcare dataset
```shell
python exe_physio.py --testmissingratio [missing ratio] --nsample [number of samples]
```

### imputation for the healthcare dataset with pretrained model
```shell
python exe_physio.py --modelfolder pretrained --testmissingratio [missing ratio] --nsample [number of samples]
```

### training and imputation for the healthcare dataset
```shell
python exe_pm25.py --nsample [number of samples]
```

### training and forecasting for the electricity dataset
```shell
python exe_forecasting.py --datatype electricity --nsample [number of samples]
```

### training and daily scenario generation for custom CSV (active_power_kw)
```shell
python exe_forecasting.py --config base_forecasting_p1_daily.yaml --datatype custom_csv --csv_path data/P1ending_cleaned_en.csv --value_col active_power_kw --time_col date --daily_agg mean --history_length 30 --pred_length 7 --valid_length 14 --test_length 30 --nsample 100 --device cuda:0
```
Use `--distribution_loss wasserstein` or `--distribution_loss kl` to override the config.

### Visualize results
'visualize_examples.ipynb' is a notebook for visualizing results.

For forecasting scenario plots from `generated_outputs_nsample*.pk`:
```shell
python visualize_forecasting_scenarios.py --result_path save/forecasting_custom_csv_20260330_181222/generated_outputs_nsample100.pk --case_idx 0 --feature_idx 0
```

For "first 6 months training -> future K-scenario generation -> coverage evaluation":
```shell
python exe_sixmonth_scenarios.py --config base_forecasting_p1_daily.yaml --csv_path data/P1ending_cleaned_en.csv --value_col active_power_kw --time_col date --samples_per_day 96 --history_length 30 --pred_length 7 --train_months 6 --k_scenarios 100 --device cpu
```
Outputs include:
- `scenario_outputs_k*.pk` (all generated scenarios and coverage metrics)
- `scenario_case_*.png` (single-window day-mean visualization)
- `scenario_nearest_case_*.png` (top-N closest generated scenarios to real future)
- `coverage_by_horizon.png` (coverage curve by forecast day step)

For multiple k comparison in one run:
```shell
python exe_sixmonth_scenarios.py --config base_forecasting_p1_daily.yaml --csv_path data/P1ending_cleaned_en.csv --value_col active_power_kw --time_col date --samples_per_day 96 --history_length 30 --pred_length 7 --train_months 6 --k_list 20,50,100,200 --device cpu
```
This also outputs `coverage_vs_k.png`.

For date-agnostic unconditional generation + clustering + future coverage:
```shell
python exe_unconditional_cluster_scenarios.py --config base_unconditional_cluster.yaml --csv_path data/P1ending_cleaned_en.csv --value_col active_power_kw --time_col date --samples_per_day 96 --train_months 6 --num_generated 200 --num_clusters 10 --cluster_method kshape --coverage_method mahalanobis --coverage_threshold_quantile 0.9 --rated_power_kw 2500 --min_power_kw 0 --distribution_loss wasserstein --distribution_loss_weight 0.1 --device cpu
```
Coverage methods in code:
- `mahalanobis` (default)
- `center_radius`
- `density_threshold`
- `earth_mover` (Wasserstein/EMD style)

Cluster methods:
- `kshape` (default, shape-normalized approximation)
- `kmeans`

To export "each generated scenario vs nearest future" figures:
```shell
python exe_unconditional_cluster_scenarios.py --config base_unconditional_cluster.yaml --csv_path data/P1ending_cleaned_en.csv --value_col active_power_kw --time_col date --samples_per_day 96 --train_months 6 --num_generated 200 --num_clusters 10 --cluster_method kshape --coverage_method mahalanobis --coverage_threshold_quantile 0.9 --rated_power_kw 2500 --min_power_kw 0 --distribution_loss wasserstein --distribution_loss_weight 0.1 --device cpu --plot_each_generated_nearest --max_nearest_plots 200
```
You can also run the packaged shell script:
```shell
bash run_unconditional_cluster.sh
```
For Windows PowerShell:
```powershell
powershell -ExecutionPolicy Bypass -File .\run_unconditional_cluster.ps1
```
Outputs include:
- `generated_scenarios_all.png`: all generated scenarios
- `generated_vs_all_future.png`: generated scenarios overlaid with all future curves
- `cluster_centers.png`: cluster-center scenarios
- `cluster_<id>_nearest_future.png`: each center vs closest future day curve
- `scenario_<id>_nearest_future.png`: each generated scenario vs closest future day curve (if enabled)
- `future_coverage_details.csv`: future coverage detail by day
- `summary.json`: overall coverage and run summary

## Acknowledgements

A part of the codes is based on [BRITS](https://github.com/caow13/BRITS) and [DiffWave](https://github.com/lmnt-com/diffwave)

## Citation
If you use this code for your research, please cite our paper:

```
@inproceedings{tashiro2021csdi,
  title={CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation},
  author={Tashiro, Yusuke and Song, Jiaming and Song, Yang and Ermon, Stefano},
  booktitle={Advances in Neural Information Processing Systems},
  year={2021}
}
```
