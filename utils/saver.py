import os
import csv
import wandb
import json
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter

import torch
import torchvision

import numpy as np 
import matplotlib.pyplot as plt


class Saver:
    def __init__(self, output_folder, args, experiment_dir_override=None, wandb_run_id=None):
        self.experiment_name = args['experiment_name']
        self.wandb_mode, self.wandb_project, self.wandb_entity = (
            args['wandb_mode'], args['wandb_project'], args['wandb_entity'])
        self.wandb_tags = args['wandb_tags']
        if self.wandb_mode not in {"online", "offline", "disabled"}:
            raise ValueError(f"Unsupported wandb_mode: {self.wandb_mode!r}")

        self.metrics_table, self.columns, self.rows = None, None, []
        self.wandb_enabled = False
        self.wandb_run = self.wandb_run_id = self.wandb_run_dir = None
        self.wandb_project_url = self.wandb_run_url = self.wandb_info = None
        self.best_csv_file = None

        os.makedirs(output_folder, exist_ok=True)

        # ---- Resume vs. fresh dir ----
        if experiment_dir_override and os.path.isdir(experiment_dir_override):
            self.experiment_dir = experiment_dir_override
            print(f"[SAVER] Resuming into existing dir: {self.experiment_dir}")
        else:
            timestamp_str = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.experiment_dir = os.path.join(
                output_folder, f'run-{timestamp_str}-{self.experiment_name}')
            print(f"[SAVER] New experiment dir: {self.experiment_dir}")

        os.makedirs(self.experiment_dir, exist_ok=True)
        print(f"[SAVER] Config | experiment={self.experiment_name} | "
            f"wandb_mode={self.wandb_mode} | wandb_project={self.wandb_project}")

        self.writer = SummaryWriter(str(self.experiment_dir), flush_secs=30)

        # ---- metrics.csv — append if exists, else write header ----
        self.metrics_csv_file = os.path.join(self.experiment_dir, 'metrics.csv')
        if not os.path.isfile(self.metrics_csv_file):
            with open(self.metrics_csv_file, 'w', encoding='utf-8', newline='') as f:
                csv.writer(f).writerow(['metric', 'epoch', 'value'])

        self.ckpt_dir = os.path.join(self.experiment_dir, 'ckpt')
        self.vis_dir = os.path.join(self.experiment_dir, 'vis')
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.vis_dir, exist_ok=True)

        # ---- W&B init (same as before) ----
        try:
            init_kwargs = {
                "settings": wandb.Settings(mode=self.wandb_mode, project=self.wandb_project),
                "entity": self.wandb_entity,
                "tags": self.wandb_tags,
                "name": self.experiment_name,
                "config": args,
                "dir": self.experiment_dir,
            }
            if wandb_run_id:
                init_kwargs["id"] = wandb_run_id
                init_kwargs["resume"] = "allow"      # "allow" امن‌تر از "must" است
                print(f"[SAVER] Resuming W&B run: {wandb_run_id}")

            self.wandb_run = wandb.init(**init_kwargs)
            self.wandb_enabled = (self.wandb_mode != 'disabled') and (self.wandb_run is not None)

            if self.wandb_enabled:
                self.wandb_run_id = self.wandb_run.id             # ← id واقعی (جدید یا ادامه‌یافته)
                self.wandb_run_dir = self.wandb_run.dir
                self.wandb_project_url = self.wandb_run.project_url
                self.wandb_run_url = self.wandb_run.url

                print(f"[SAVER] W&B Initialized:")
                print(f"[SAVER] {'Project Name':<14}: {self.wandb_project}")
                print(f"[SAVER] {'Run Name':<14}: {self.experiment_name}")
                print(f"[SAVER] {'Run ID':<14}: {self.wandb_run_id}")
                print(f"[SAVER] {'Local Dir':<14}: {self.wandb_run_dir}")
                print(f"[SAVER] {'Run URL':<14}: {self.wandb_run_url}\n")

                self.wandb_info = {
                    'project_name': self.wandb_project,
                    'run_name': self.experiment_name,
                    'run_id': self.wandb_run_id,
                    'local_dir': self.wandb_run_dir,
                    'project_url': self.wandb_project_url,
                    'run_url': self.wandb_run_url,
                }
            else:
                print(f"[SAVER] W&B logging inactive | mode={self.wandb_mode}\n")
        except Exception as e:
            self.wandb_enabled = False
            self.wandb_run = None
            self.wandb_run_id = None
            print(f"[WARNING] W&B initialization failed | error={type(e).__name__}: {e}")
            print(f"[SAVER] Continuing with local logging only.\n")   

    def log_cmd(self, cmd):
        print(f"[SAVER] Command: {cmd}")
        self.writer.add_text('cmd', cmd, 0)
        self.writer.flush()

        out_path = os.path.join(self.experiment_dir, 'cmd.json')
        with open(out_path, 'w', encoding='utf-8') as fp: json.dump({'cmd': cmd}, fp, indent=2, ensure_ascii=False)
        print(f"[SAVER] Command saved: {out_path}\n")

        try:
            if getattr(self, 'wandb_enabled', False) and self.wandb_run is not None: self.wandb_run.config.update({'cmd': cmd}, allow_val_change=True)
        except Exception as e: print(f"[SAVER] WARNING: wandb.config.update('cmd') failed: {type(e).__name__}: {e}\n")          

    def log_hparams(self,params_dict):
        hparams_str = json.dumps(params_dict, indent=2, default=str, ensure_ascii=False)      
        try:
            self.writer.add_text("hparams", hparams_str, 0)
            self.writer.flush()
        except Exception as e: print(f"[WARNING] TensorBoard hyperparameter logging failed: {type(e).__name__}: {e}")

        if self.wandb_enabled and self.wandb_run is not None:
            try: self.wandb_run.config.update(params_dict, allow_val_change=True)
            except Exception as e: print(f"[WARNING] WandB config update failed: {type(e).__name__}: {e}")        
    
        out_path = os.path.join(self.experiment_dir, 'hparams.json')
        print(f"[SAVER] JSON output path: {out_path}")
    
        try:
            with open(out_path, 'w', encoding='utf-8') as fp: json.dump(params_dict, fp, indent=2, default=str, ensure_ascii=False)
        except Exception as e: print(f"[ERROR] Failed to save hparams.json: {type(e).__name__}: {e}")
        print()

    def create_best_csv(self, best_metric):
        self.best_csv_file = os.path.join(self.experiment_dir, 'best.csv')
        if not os.path.isfile(self.best_csv_file):
            with open(self.best_csv_file, 'w', encoding='utf-8', newline='') as f:
                csv.writer(f).writerow(['epoch', best_metric])
            print(f"[SAVER] Best CSV created: {self.best_csv_file}")
        else:
            print(f"[SAVER] Best CSV exists (will append): {self.best_csv_file}")

    def log_scalar(self, name, value, iter_n, log_to_csv=True):
        self.writer.add_scalar(name, value, iter_n)
        if self.wandb_enabled:
            try: wandb.log({name: value, "epoch": iter_n}, step=iter_n)
            except Exception as e: print(f"[WARNING] wandb.log failed for '{name}': {type(e).__name__}: {e}")
        if log_to_csv:
            with open(self.metrics_csv_file, 'a', encoding='utf-8', newline='') as f: csv.writer(f).writerow([name, iter_n, value])

    def wb_mask(self, img, mask, gt):
        pred_shifted = mask.astype(np.uint8) + 2
        return wandb.Image(
            img,
            masks={
                "ground_truth": {
                    "mask_data": gt.astype(np.uint8),
                    "class_labels": {0: "background", 1: "polyp"},
                },
                "prediction": {
                    "mask_data": pred_shifted,
                    "class_labels": {2: "background", 3: "polyp"},
                },
            },
        )

    @torch.no_grad()
    def log_samples_2d(self, images, masks, ground_truth, step, name, phase):
        if not self.wandb_enabled: return

        if masks.dim() == 4:
            if masks.shape[1] != 1: raise ValueError(f"log_samples_2d expects masks with 1 channel, got shape {tuple(masks.shape)}. Extract polyp channel first.")
            masks = masks.squeeze(1)
        if ground_truth.dim() == 4:
            if ground_truth.shape[1] != 1: raise ValueError(f"log_samples_2d expects ground_truth with 1 channel, got shape {tuple(ground_truth.shape)}.")
            ground_truth = ground_truth.squeeze(1)

        imgs_hwc = images.detach().float().permute(0, 2, 3, 1).cpu().numpy()
        masks_np = masks.detach().cpu().numpy().round().astype(np.uint8)
        gt_np    = ground_truth.detach().cpu().numpy().round().astype(np.uint8)

        imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        imagenet_std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        imgs_hwc = imgs_hwc * imagenet_std + imagenet_mean
        imgs_hwc = np.clip(imgs_hwc, 0.0, 1.0)

        B = images.shape[0]
        for b in range(B):
            wandb_img = self.wb_mask(imgs_hwc[b], masks_np[b], gt_np[b])
            wandb.log({f"Segmentation/{phase}/{name}/sample_{b}": wandb_img}, step=step)

    def log_best(self, epoch, best_value):
        with open(self.best_csv_file, 'a', encoding='utf-8', newline='') as f:
            csv.writer(f).writerow([epoch, best_value])
            f.flush()

    def save_model(self, net, name, step, fixed_name = False):
        filename = f'{name}.pth' if fixed_name else f'{name}_{step:05d}.pth'
        path = os.path.join(str(self.ckpt_dir), filename)
        torch.save(net.state_dict(), path)
        print(f"[SAVER] Checkpoint saved: {path}")
        return path        

    @torch.no_grad()
    def save_batch(self, images, name, step, remove_batch_dim=True, subfolder='', cmap=None, normalize=False):
        os.makedirs(os.path.join(self.vis_dir, subfolder), exist_ok=True)
    
        if remove_batch_dim:
            images = images.squeeze(0)
            if images.dim() == 2: images = images.unsqueeze(0)
            elif images.dim() == 3 and images.shape[0] not in (1, 3): images = images.unsqueeze(1)

        if normalize:
            denom = images.max() - images.min() + 1e-8
            images = (images - images.min()) / denom
                
        if cmap is not None:
            if images.dim() == 4 and images.shape[1] == 1: images = images.squeeze(1)
            elif images.dim() == 3 and images.shape[0] == 1: images = images.squeeze(0)
            colormap = plt.get_cmap(cmap)
            np_imgs = images.cpu().numpy()
            color_imgs = colormap(np_imgs)
            color_imgs = (color_imgs[..., :3] * 255).astype(np.uint8)
            color_imgs = np.transpose(color_imgs, (0, 3, 1, 2)) if color_imgs.ndim == 4 else np.transpose(color_imgs, (2, 0, 1))
            images = torch.from_numpy(color_imgs).float() / 255.0
            
        torchvision.utils.save_image(images, os.path.join(self.vis_dir, subfolder, f'{name}_{step}.png'))

    def save_data(self,data,name, subfolder=''):
        os.makedirs(os.path.join(self.experiment_dir, subfolder), exist_ok=True)
        torch.save(data, os.path.join(self.experiment_dir, subfolder, f'{name}.pth'))
        
    def save_json(self, data, name: str, subfolder: str = ''):
        out_dir = os.path.join(self.experiment_dir, subfolder)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f'{name}.json')
        def _sanitize(obj):
            if isinstance(obj, float): return None if not np.isfinite(obj) else obj
            if isinstance(obj, dict): return {k: _sanitize(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)): return [_sanitize(x) for x in obj]
            if isinstance(obj, np.floating): return None if not np.isfinite(float(obj)) else float(obj)
            if isinstance(obj, (np.integer, np.bool_)): return obj.item()
            return obj
        with open(out_path, 'w', encoding='utf-8') as f: json.dump(_sanitize(data), f, default=str, indent=2, ensure_ascii=False)
        print(f"[SAVER] JSON saved: {out_path}")
        return out_path
        
    def log_histogram(self, name: str, values: torch.Tensor, iter_n: int):
        if not self.wandb_enabled: return
        try: 
            data = [[float(s)] for s in values if np.isfinite(float(s))]
            if len(data) == 0:
                print(f"[SAVER] Skipping empty histogram: {name}")
                return
            table = wandb.Table(data=data, columns=[f"{name}"])
            wandb.log({f'{name}_histogram': wandb.plot.histogram(table, f"{name}", title=f"{name} Histogram")}, step=iter_n)
        except Exception as e: print(f"[SAVER] log_histogram '{name}' failed: {type(e).__name__}: {e}")    
        
    def close(self):
        try: self.writer.close()
        except Exception as e: print(f"[SAVER] TensorBoard writer close failed: {type(e).__name__}: {e}")
        if self.wandb_enabled and self.wandb_run is not None:
            try: self.wandb_run.finish()
            except Exception as e: print(f"[SAVER] W&B run finish failed: {type(e).__name__}: {e}")
    
    def create_table(self, columns=None):
        if columns is None: columns = ["Step"]
        self.columns = columns
        self.metrics_table = wandb.Table(columns=self.columns)
        self.rows = []
            
    def log_table_row(self, step: int, metrics_dict: dict):
        if self.metrics_table is None or self.columns is None: raise RuntimeError("You must call create_table(...) before logging metrics.")
        row_data = []
        for col in self.columns:
            if col == "Step": row_data.append(step)
            else:
                val = metrics_dict.get(col, None)
                if isinstance(val, torch.Tensor): val = val.item()
                elif isinstance(val, np.ndarray): val = val.item()
                if isinstance(val, float): val = round(val, 4)
                row_data.append(val)

        
        self.rows.append(row_data)
        self.metrics_table.add_data(*row_data)
        
        if self.wandb_enabled:
            try: wandb.log({"metrics_table": self.metrics_table, "EPOCH": step}, step=step)
            except Exception as e: print(f"[SAVER] log_table_row failed: {type(e).__name__}: {e}")
        
