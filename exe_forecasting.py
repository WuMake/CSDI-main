import argparse
import torch
import datetime
import json
import yaml
import os

from main_model import CSDI_Forecasting
from dataset_forecasting import get_dataloader
from utils import train, evaluate

parser = argparse.ArgumentParser(description="CSDI")
parser.add_argument("--config", type=str, default="base_forecasting.yaml")
parser.add_argument("--datatype", type=str, default="electricity")
parser.add_argument('--device', default='cuda:0', help='Device for Attack')
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--unconditional", action="store_true")
parser.add_argument("--modelfolder", type=str, default="")
parser.add_argument("--nsample", type=int, default=100)
parser.add_argument("--csv_path", type=str, default="")
parser.add_argument("--value_col", type=str, default="active_power_kw")
parser.add_argument("--time_col", type=str, default="date")
parser.add_argument("--daily_agg", type=str, default="mean", choices=["mean", "sum", "max", "min"])
parser.add_argument("--history_length", type=int, default=None)
parser.add_argument("--pred_length", type=int, default=None)
parser.add_argument("--valid_length", type=int, default=None)
parser.add_argument("--test_length", type=int, default=None)
parser.add_argument("--distribution_loss", type=str, default=None, choices=["none", "wasserstein", "kl"])
parser.add_argument("--distribution_loss_weight", type=float, default=None)

args = parser.parse_args()
print(args)

path = "config/" + args.config
with open(path, "r") as f:
    config = yaml.safe_load(f)

config["model"]["is_unconditional"] = args.unconditional
if args.distribution_loss is not None:
    config["model"]["distribution_loss"] = args.distribution_loss
if args.distribution_loss_weight is not None:
    config["model"]["distribution_loss_weight"] = args.distribution_loss_weight

print(json.dumps(config, indent=4))

if args.datatype == "electricity":
    history_length = 168 if args.history_length is None else args.history_length
    pred_length = 24 if args.pred_length is None else args.pred_length
    valid_length = 24 * 5 if args.valid_length is None else args.valid_length
    test_length = 24 * 7 if args.test_length is None else args.test_length
else:
    history_length = 30 if args.history_length is None else args.history_length
    pred_length = 7 if args.pred_length is None else args.pred_length
    valid_length = 14 if args.valid_length is None else args.valid_length
    test_length = 30 if args.test_length is None else args.test_length

current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
foldername = "./save/forecasting_" + args.datatype + '_' + current_time + "/"
print('model folder:', foldername)
os.makedirs(foldername, exist_ok=True)
with open(foldername + "config.json", "w") as f:
    json.dump(config, f, indent=4)

train_loader, valid_loader, test_loader, scaler, mean_scaler = get_dataloader(
    datatype=args.datatype,
    device= args.device,
    batch_size=config["train"]["batch_size"],
    history_length=history_length,
    pred_length=pred_length,
    valid_length=valid_length,
    test_length=test_length,
    csv_path=args.csv_path,
    value_col=args.value_col,
    time_col=args.time_col,
    daily_agg=args.daily_agg,
)
target_dim = train_loader.dataset.main_data.shape[1]

model = CSDI_Forecasting(config, args.device, target_dim).to(args.device)

if args.modelfolder == "":
    train(
        model,
        config["train"],
        train_loader,
        valid_loader=valid_loader,
        foldername=foldername,
    )
else:
    model.load_state_dict(torch.load("./save/" + args.modelfolder + "/model.pth"))
model.target_dim = target_dim
evaluate(
    model,
    test_loader,
    nsample=args.nsample,
    scaler=scaler,
    mean_scaler=mean_scaler,
    foldername=foldername,
)
