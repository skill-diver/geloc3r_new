# # training code for Reloc3r
# # references: DUSt3R: https://github.com/naver/dust3r


# import argparse
# import datetime
# import json
# import numpy as np
# import os
# import sys
# import time
# from collections import defaultdict
# from pathlib import Path
# from typing import Sized

# import torch
# # torch.autograd.detect_anomaly(True)
# import torch.backends.cudnn as cudnn
# from torch.utils.tensorboard import SummaryWriter
# torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12

# from reloc3r.reloc3r_relpose import Reloc3rRelpose
# from reloc3r.datasets import get_data_loader  # noqa
# from reloc3r.loss import * # noqa: F401

# import croco.utils.misc as misc  # noqa
# from croco.utils.misc import NativeScalerWithGradNormCount as NativeScaler  # noqa

# from pdb import set_trace as bb


# def get_args_parser():
#     parser = argparse.ArgumentParser('Reloc3r training', add_help=False)
#     # model and criterion
#     parser.add_argument('--model', default="Reloc3rRelpose(img_size=512)",
#                         type=str, help="string containing the model to build")
#     parser.add_argument('--pretrained', default=None, 
#                         type=str, help='path of a starting checkpoint')
#     parser.add_argument('--train_criterion', default="RelativeCameraPoseRegression(L21)",
#                         type=str, help="train criterion")
#     parser.add_argument('--test_criterion', default="RelativeCameraPoseRegression(L21)", 
#                         type=str, help="test criterion")

#     # dataset
#     parser.add_argument('--train_dataset', required=True, 
#                         type=str, help="training set")
#     parser.add_argument('--test_dataset', default='[None]', 
#                         type=str, help="testing set")

#     # training
#     parser.add_argument('--seed', default=0, 
#                         type=int, help="Random seed")
#     parser.add_argument('--batch_size', default=64, 
#                         type=int, help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus")
#     parser.add_argument('--accum_iter', default=1, 
#                         type=int, help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)")
#     parser.add_argument('--epochs', default=100, 
#                         type=int, help="Maximum number of epochs for the scheduler")

#     parser.add_argument('--weight_decay', default=0.05, 
#                         type=float, help="weight decay (default: 0.05)")
#     parser.add_argument('--lr', default=1e-6, 
#                         type=float, metavar='LR', help='learning rate (absolute lr)')
#     parser.add_argument('--blr', default=1.5e-4, 
#                         type=float, metavar='LR', help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
#     parser.add_argument('--min_lr', default=0., 
#                         type=float, metavar='LR', help='lower lr bound for cyclic schedulers that hit 0')
#     parser.add_argument('--warmup_epochs', default=40, 
#                         type=int, metavar='N', help='epochs to warmup LR')

#     parser.add_argument('--amp', default=0,
#                         type=int, choices=[0, 1], help="Use Automatic Mixed Precision for pretraining")

#     # others
#     parser.add_argument('--num_workers', default=8, type=int)
#     parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
#     parser.add_argument('--local_rank', default=-1, type=int)
#     parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

#     parser.add_argument('--eval_freq', default=1, 
#                         type=int, help='Test loss evaluation frequency')
#     parser.add_argument('--save_freq', default=1, 
#                         type=int, help='frequence (number of epochs) to save checkpoint in checkpoint-last.pth')
#     parser.add_argument('--keep_freq', default=20, 
#                         type=int, help='frequence (number of epochs) to save checkpoint in checkpoint-%d.pth')
#     parser.add_argument('--print_freq', default=20, 
#                         type=int, help='frequence (number of iterations) to print infos while training')

#     parser.add_argument('--freeze_encoder', action="store_true", help='freeze encoder')
    
#     # output dir
#     parser.add_argument('--output_dir', default='./checkpoints/tmp', 
#                         type=str, help="path where to save the output")
#     return parser


# def main(args):
#     misc.init_distributed_mode(args)
#     global_rank = misc.get_rank()
#     world_size = misc.get_world_size()

#     print("output_dir: "+args.output_dir)
#     if args.output_dir:
#         Path(args.output_dir).mkdir(parents=True, exist_ok=True)

#     # auto resume
#     last_ckpt_fname = os.path.join(args.output_dir, f'checkpoint-last.pth')
#     args.resume = last_ckpt_fname if os.path.isfile(last_ckpt_fname) else None

#     print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
#     print("{}".format(args).replace(', ', ',\n'))

#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     device = torch.device(device)


#     # fix the seed
#     seed = args.seed + misc.get_rank()
#     torch.manual_seed(seed)
#     np.random.seed(seed)

#     cudnn.benchmark = True

#     # training dataset and loader
#     print('Building train dataset {:s}'.format(args.train_dataset))
#     #  dataset and loader
#     data_loader_train = build_dataset(args.train_dataset, args.batch_size, args.num_workers, test=False)
#     print('Building test dataset {:s}'.format(args.test_dataset))
#     data_loader_test = {dataset.split('(')[0]: build_dataset(dataset, args.batch_size, args.num_workers, test=True)
#                         for dataset in args.test_dataset.split('+')}

#     # model
#     print('Loading model: {:s}'.format(args.model))
#     model = eval(args.model)
#     print(f'>> Creating train criterion = {args.train_criterion}')
#     train_criterion = eval(args.train_criterion).to(device)
#     print(f'>> Creating test criterion = {args.test_criterion or args.train_criterion}')
#     test_criterion = eval(args.test_criterion or args.criterion).to(device)

#     model.to(device)
#     model_without_ddp = model
#     print("Model = %s" % str(model_without_ddp))

#     if args.pretrained and not args.resume:
#         print('Loading pretrained: ', args.pretrained)
#         ckpt = torch.load(args.pretrained, map_location=device, weights_only=False)
#         if 'model' in ckpt: 
#             ckpt = ckpt['model']
#         new_ckpt = dict(ckpt)
#         if any(k.startswith('dec_blocks2') for k in ckpt):
#             for key, value in ckpt.items():
#                 if key.startswith('dec_blocks2'):
#                     new_ckpt[key.replace('dec_blocks2', 'dec_blocks')] = value
#         ckpt = new_ckpt
#         print(model.load_state_dict(ckpt, strict=False))
#         del ckpt        # in case it occupies memory
#         del new_ckpt    # in case it occupies memory
    
#     eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
#     if args.lr is None:  # only base_lr is specified
#         args.lr = args.blr * eff_batch_size / 256
#     print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
#     print("actual lr: %.2e" % args.lr)
#     print("accumulate grad iterations: %d" % args.accum_iter)
#     print("effective batch size: %d" % eff_batch_size)

#     if args.distributed:
#         model = torch.nn.parallel.DistributedDataParallel(
#             model, device_ids=[args.gpu], find_unused_parameters=True, static_graph=False)
#         model_without_ddp = model.module

#     if args.freeze_encoder:
#         model_without_ddp.freeze_encoder() 
#         # input('freeze encoder')
    
#     # following timm: set wd as 0 for bias and norm layers
#     param_groups = misc.get_parameter_groups(model_without_ddp, args.weight_decay)
#     optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
#     print(optimizer)
#     loss_scaler = NativeScaler()

#     def write_log_stats(epoch, train_stats, test_stats):
#         if misc.is_main_process():
#             if log_writer is not None:
#                 log_writer.flush()

#             log_stats = dict(epoch=epoch, **{f'train_{k}': v for k, v in train_stats.items()})
#             for test_name in data_loader_test:
#                 if test_name not in test_stats:
#                     continue
#                 log_stats.update({test_name+'_'+k: v for k, v in test_stats[test_name].items()})

#             with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
#                 f.write(json.dumps(log_stats) + "\n")

#     def save_model(epoch, fname, best_so_far):
#         misc.save_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer,
#                         loss_scaler=loss_scaler, epoch=epoch, fname=fname, best_so_far=best_so_far)

#     best_so_far = misc.load_model(args=args, model_without_ddp=model_without_ddp,
#                                   optimizer=optimizer, loss_scaler=loss_scaler)

#     best_so_far = float('inf')
#     if global_rank == 0 and args.output_dir is not None:
#         log_writer = SummaryWriter(log_dir=args.output_dir)
#     else:
#         log_writer = None

#     print(f"Start training for {args.epochs} epochs")
#     start_time = time.time()
#     train_stats = test_stats = {}
#     for epoch in range(args.start_epoch, args.epochs+1):

#         # Save immediately the last checkpoint
#         if epoch > args.start_epoch:
#             if args.save_freq and epoch % args.save_freq == 0 or epoch == args.epochs:
#                 save_model(epoch-1, 'last', best_so_far)

#         # Test on multiple datasets
#         new_best = False
#         if (epoch > 0 and args.eval_freq > 0 and epoch % args.eval_freq == 0):
#             test_stats = {}
#             for test_name, testset in data_loader_test.items():
#                 stats = test_one_epoch(model, test_criterion, testset,
#                                        device, epoch, log_writer=log_writer, args=args, prefix=test_name)
#                 test_stats[test_name] = stats

#                 # save best checkpoint measured by loss
#                 if stats['loss_med'] < best_so_far:
#                     best_so_far = stats['loss_med']
#                     new_best = True

#         # Save more stuff
#         write_log_stats(epoch, train_stats, test_stats)

#         if epoch > args.start_epoch:
#             if args.keep_freq and epoch % args.keep_freq == 0:
#                 save_model(epoch-1, str(epoch), best_so_far)
#             if new_best:
#                 save_model(epoch-1, 'best', best_so_far)
#         if epoch >= args.epochs:
#             break  # exit after writing last test to disk

#         # Train
#         train_stats = train_one_epoch(
#             model, train_criterion, data_loader_train,
#             optimizer, device, epoch, loss_scaler,
#             log_writer=log_writer,
#             args=args)

#     total_time = time.time() - start_time
#     total_time_str = str(datetime.timedelta(seconds=int(total_time)))
#     print('Training time {}'.format(total_time_str))

#     save_final_model(args, args.epochs, model_without_ddp, best_so_far=best_so_far)


# def build_dataset(dataset, batch_size, num_workers, test=False):
#     split = ['Train', 'Test'][test]
#     print(f'Building {split} Data loader for dataset: ', dataset)
#     loader = get_data_loader(dataset,
#                              batch_size=batch_size,
#                              num_workers=num_workers,
#                              pin_mem=True,
#                              shuffle=not (test),
#                              drop_last=not (test))

#     print(f"{split} dataset length: ", len(loader))
#     return loader


# def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                     data_loader: Sized, optimizer: torch.optim.Optimizer,
#                     device: torch.device, epoch: int, loss_scaler,
#                     args, log_writer=None):
#     """ Trains the model for one epoch. """
#     model.train() # Set model to training mode
#     metric_logger = misc.MetricLogger(delimiter="  ")
#     metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.7f}'))
#     header = f'Train Epoch: [{epoch}]'
#     accum_iter = args.accum_iter

#     # Assuming loss_of_one_batch is correctly defined/imported from reloc3r.loss
#     # Make sure L21 is defined/imported if used by the default criterion
#     original_criterion_for_debug = None
#     if isinstance(criterion, (SymmetricDescriptorGuidedPoseLoss, MinimalSymmetricPoseLoss)): # Check if using one of the potentially problematic losses
#          try:
#              original_criterion_for_debug = RelativeCameraPoseRegression(L21).to(device)
#              print("Debug: Comparing loss with RelativeCameraPoseRegression.")
#          except Exception as e:
#              print(f"Warning: Failed to create comparison criterion: {e}")


#     optimizer.zero_grad() # Zero gradients at the start

#     for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
#         epoch_f = epoch - 1 + (data_iter_step + 1) / len(data_loader)

#         if data_iter_step % accum_iter == 0:
#             misc.adjust_learning_rate(optimizer, epoch_f, args) # Adjust LR based on iteration

#         # Calculate loss for the batch using the main criterion
#         # Pass data_iter_step for debug prints inside loss_of_one_batch
#         loss_tuple = loss_of_one_batch(
#             batch, model, criterion, device,
#             use_amp=bool(args.amp), ret='loss', data_iter_step=data_iter_step
#         )

#         # --- DEBUG: Loss Comparison (Optional) ---
#         # if original_criterion_for_debug and data_iter_step < 5:
#         #      try:
#         #          comp_loss_tuple = loss_of_one_batch(deepcopy(batch), model, original_criterion_for_debug, device, use_amp=bool(args.amp), ret='loss', data_iter_step=data_iter_step)
#         #          if comp_loss_tuple:
#         #               print(f"\n--- Iter {data_iter_step} Loss Comparison ---")
#         #               print(f"Main Loss ({type(criterion).__name__}): {float(loss_tuple[0]):.6f}")
#         #               print(f"Orig Loss ({type(original_criterion_for_debug).__name__}): {float(comp_loss_tuple[0]):.6f}")
#         #               print(f"Difference: {abs(float(loss_tuple[0]) - float(comp_loss_tuple[0])):.6e}")
#         #               print("------------------------------------")
#         #      except Exception as e_comp: print(f"Error comparing loss: {e_comp}")
#         # --- End DEBUG ---


#         if loss_tuple is None or not isinstance(loss_tuple, tuple) or len(loss_tuple) != 2:
#              print(f"Warning: Invalid loss_tuple received from loss_of_one_batch (Iter {data_iter_step}). Skipping update.")
#              if args.distributed: torch.distributed.barrier() # Sync before continuing loop
#              continue

#         loss, loss_details = loss_tuple
#         # Ensure loss is a scalar tensor before proceeding
#         if not torch.is_tensor(loss) or loss.ndim != 0:
#              print(f"Warning: loss is not a scalar tensor (Iter {data_iter_step}, type={type(loss)}). Skipping update.")
#              if args.distributed: torch.distributed.barrier()
#              continue

#         loss_value = loss.item() # Get float value for checking and logging

#         if not math.isfinite(loss_value):
#             print(f"ERROR: Non-finite loss ({loss_value}) at epoch {epoch}, iter {data_iter_step}. Stopping.")
#             # Consider saving state before exiting
#             # if misc.is_main_process(): save_model(args=args, ...)
#             sys.exit(1)

#         loss = loss / accum_iter # Scale loss for accumulation

#         # AMP backward pass
#         grad_norm = loss_scaler(loss, optimizer, parameters=model.parameters(),
#                                 update_grad=(data_iter_step + 1) % accum_iter == 0)

#         if (data_iter_step + 1) % accum_iter == 0:
#             optimizer.zero_grad() # Zero gradients after optimizer step

#         torch.cuda.synchronize() # Wait for GPU ops

#         # Log metrics
#         lr = optimizer.param_groups[0]["lr"]
#         metric_logger.update(lr=lr)
#         metric_logger.update(loss=loss_value) # Log unscaled loss value
#         if isinstance(loss_details, dict):
#              # Sanitize details for logging (convert tensors to float)
#              scalar_details = {k: (v.item() if isinstance(v, torch.Tensor) else float(v))
#                                for k, v in loss_details.items()
#                                if isinstance(v, (torch.Tensor, float, int, np.number))}
#              metric_logger.update(**scalar_details)

#         # Log to TensorBoard periodically
#         if log_writer is not None and (data_iter_step + 1) % (accum_iter * args.print_freq) == 0:
#              if misc.is_main_process():
#                  epoch_1000x = int(epoch_f * 1000)
#                  log_writer.add_scalar('train/lr', lr, epoch_1000x)
#                  # Log averaged metrics from logger
#                  for name, meter in metric_logger.meters.items():
#                       if hasattr(meter, 'global_avg') and isinstance(meter.global_avg, (float, int)):
#                            log_writer.add_scalar(f'train/{name}', meter.global_avg, epoch_1000x)


#     # Final synchronization and logging for the epoch
#     metric_logger.synchronize_between_processes()
#     print(f"Epoch {epoch} Training - Averaged Stats: {metric_logger}")
#     return {k: meter.global_avg for k, meter in metric_logger.meters.items() if hasattr(meter, 'global_avg')}



# @torch.no_grad()
# def test_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                    data_loader: Sized, device: torch.device, epoch: int,
#                    args, log_writer=None, prefix='test'):

#     model.eval()
#     metric_logger = misc.MetricLogger(delimiter="  ")
#     metric_logger.meters = defaultdict(lambda: misc.SmoothedValue(window_size=9**9))
#     header = 'Test Epoch: [{}]'.format(epoch)

#     if log_writer is not None:
#         print('log_dir: {}'.format(log_writer.log_dir))

#     if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
#         data_loader.dataset.set_epoch(epoch)
#     if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
#         data_loader.sampler.set_epoch(epoch)

#     for _, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
#         loss_tuple = loss_of_one_batch(batch, model, criterion, device,
#                                        use_amp=bool(args.amp), ret='loss')
#         # loss_tuple = loss_of_one_batch(batch, model, criterion, device,
#         #                        use_amp=bool(args.amp),
#         #                        ret='loss',
#         #                        data_iter_step=data_iter_step) # Pass the current step
        
#         loss_value, loss_details = loss_tuple  # criterion returns two values
#         metric_logger.update(loss=float(loss_value), **loss_details)

#     # gather the stats from all processes
#     metric_logger.synchronize_between_processes()
#     print("Averaged stats:", metric_logger)

#     aggs = [('avg', 'global_avg'), ('med', 'median')]
#     results = {f'{k}_{tag}': getattr(meter, attr) for k, meter in metric_logger.meters.items() for tag, attr in aggs}

#     if log_writer is not None:
#         for name, val in results.items():
#             log_writer.add_scalar(prefix+'_'+name, val, 1000*epoch)

#     return results


# if __name__ == '__main__':
#     args = get_args_parser()
#     args = args.parse_args()
#     main(args)

# training code for Reloc3r
# references: DUSt3R: https://github.com/naver/dust3r


import argparse
import datetime
import json
import numpy as np
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Sized

import torch
# torch.autograd.detect_anomaly(True)
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12

from reloc3r.reloc3r_relpose import Reloc3rRelpose
from reloc3r.datasets import get_data_loader  # noqa
from reloc3r.loss import * # noqa: F401

import croco.utils.misc as misc  # noqa
from croco.utils.misc import NativeScalerWithGradNormCount as NativeScaler  # noqa

from pdb import set_trace as bb


def get_args_parser():
    parser = argparse.ArgumentParser('Reloc3r training', add_help=False)
    # model and criterion
    parser.add_argument('--model', default="Reloc3rRelpose(img_size=512)",
                        type=str, help="string containing the model to build")
    parser.add_argument('--pretrained', default=None, 
                        type=str, help='path of a starting checkpoint')
    parser.add_argument('--train_criterion', default="RelativeCameraPoseRegression(L21)",
                        type=str, help="train criterion")
    parser.add_argument('--test_criterion', default="RelativeCameraPoseRegression(L21)", 
                        type=str, help="test criterion")

    # dataset
    parser.add_argument('--train_dataset', required=True, 
                        type=str, help="training set")
    parser.add_argument('--test_dataset', default='[None]', 
                        type=str, help="testing set")

    # training
    parser.add_argument('--seed', default=0, 
                        type=int, help="Random seed")
    parser.add_argument('--batch_size', default=64, 
                        type=int, help="Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus")
    parser.add_argument('--accum_iter', default=1, 
                        type=int, help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)")
    parser.add_argument('--epochs', default=100, 
                        type=int, help="Maximum number of epochs for the scheduler")

    parser.add_argument('--weight_decay', default=0.05, 
                        type=float, help="weight decay (default: 0.05)")
    parser.add_argument('--lr', default=1e-6, 
                        type=float, metavar='LR', help='learning rate (absolute lr)')
    parser.add_argument('--blr', default=1.5e-4, 
                        type=float, metavar='LR', help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', default=0., 
                        type=float, metavar='LR', help='lower lr bound for cyclic schedulers that hit 0')
    parser.add_argument('--warmup_epochs', default=40, 
                        type=int, metavar='N', help='epochs to warmup LR')

    parser.add_argument('--amp', default=0,
                        type=int, choices=[0, 1], help="Use Automatic Mixed Precision for pretraining")

    # others
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')

    parser.add_argument('--eval_freq', default=1, 
                        type=int, help='Test loss evaluation frequency')
    parser.add_argument('--save_freq', default=1, 
                        type=int, help='frequence (number of epochs) to save checkpoint in checkpoint-last.pth')
    parser.add_argument('--keep_freq', default=20, 
                        type=int, help='frequence (number of epochs) to save checkpoint in checkpoint-%d.pth')
    parser.add_argument('--print_freq', default=20, 
                        type=int, help='frequence (number of iterations) to print infos while training')
    parser.add_argument('--quick_eval_fraction', default=0.0,
                        type=float, help='if >0, save periodic quick-eval checkpoints every this epoch fraction (e.g. 0.1)')
    parser.add_argument('--quick_eval_dir', default='',
                        type=str, help='directory for quick-eval checkpoints (default: <output_dir>/quick_eval)')

    parser.add_argument('--freeze_encoder', action="store_true", help='freeze encoder')
    
    # output dir
    parser.add_argument('--output_dir', default='./checkpoints/tmp', 
                        type=str, help="path where to save the output")
    return parser


def main(args):
    misc.init_distributed_mode(args)
    global_rank = misc.get_rank()
    world_size = misc.get_world_size()

    print("output_dir: "+args.output_dir)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if args.quick_eval_fraction:
        if not (0.0 < args.quick_eval_fraction <= 1.0):
            raise ValueError(f"--quick_eval_fraction must be in (0, 1], got {args.quick_eval_fraction}")
        if not args.quick_eval_dir:
            args.quick_eval_dir = os.path.join(args.output_dir, 'quick_eval')
        Path(args.quick_eval_dir).mkdir(parents=True, exist_ok=True)

    # auto resume
    last_ckpt_fname = os.path.join(args.output_dir, f'checkpoint-last.pth')
    args.resume = last_ckpt_fname if os.path.isfile(last_ckpt_fname) else None

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)


    # fix the seed
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    # training dataset and loader
    print('Building train dataset {:s}'.format(args.train_dataset))
    #  dataset and loader
    data_loader_train = build_dataset(args.train_dataset, args.batch_size, args.num_workers, test=False)
    print('Building test dataset {:s}'.format(args.test_dataset))
    data_loader_test = {dataset.split('(')[0]: build_dataset(dataset, args.batch_size, args.num_workers, test=True)
                        for dataset in args.test_dataset.split('+')}

    # model
    print('Loading model: {:s}'.format(args.model))
    model = eval(args.model)
    print(f'>> Creating train criterion = {args.train_criterion}')
    train_criterion = eval(args.train_criterion).to(device)
    print(f'>> Creating test criterion = {args.test_criterion or args.train_criterion}')
    test_criterion = eval(args.test_criterion or args.train_criterion).to(device)

    model.to(device)
    model_without_ddp = model
    print("Model = %s" % str(model_without_ddp))

    if args.pretrained and not args.resume:
        print('Loading pretrained: ', args.pretrained)
        ckpt = torch.load(args.pretrained, map_location=device, weights_only = False)
        if 'model' in ckpt: 
            ckpt = ckpt['model']
        new_ckpt = dict(ckpt)
        if any(k.startswith('dec_blocks2') for k in ckpt):
            for key, value in ckpt.items():
                if key.startswith('dec_blocks2'):
                    new_ckpt[key.replace('dec_blocks2', 'dec_blocks')] = value
        ckpt = new_ckpt
        print(model.load_state_dict(ckpt, strict=False))
        del ckpt        # in case it occupies memory
        del new_ckpt    # in case it occupies memory
    
    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256
    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)
    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True, static_graph=False)
        model_without_ddp = model.module

    if args.freeze_encoder:
        model_without_ddp.freeze_encoder() 
        model_without_ddp.freeze_desc()
        # input('freeze encoder')
    
    # following timm: set wd as 0 for bias and norm layers
    param_groups = misc.get_parameter_groups(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)
    loss_scaler = NativeScaler()

    def write_log_stats(epoch, train_stats, test_stats):
        if misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()

            log_stats = dict(epoch=epoch, **{f'train_{k}': v for k, v in train_stats.items()})
            for test_name in data_loader_test:
                if test_name not in test_stats:
                    continue
                log_stats.update({test_name+'_'+k: v for k, v in test_stats[test_name].items()})

            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    def save_model(epoch, fname, best_so_far):
        misc.save_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer,
                        loss_scaler=loss_scaler, epoch=epoch, fname=fname, best_so_far=best_so_far)

    def save_quick_eval_model(epoch, step, epoch_fraction):
        if not args.quick_eval_fraction:
            return
        checkpoint_path = Path(args.quick_eval_dir) / f'checkpoint-e{epoch:04d}-s{step:06d}.pth'
        to_save = {
            'model': model_without_ddp.state_dict(),
            'args': args,
            'epoch': epoch,
            'step_in_epoch': step,
            'epoch_fraction': epoch_fraction,
        }
        print(f'>> Saving quick-eval model to {checkpoint_path} ...')
        misc.save_on_master(to_save, checkpoint_path)

    best_so_far = misc.load_model(args=args, model_without_ddp=model_without_ddp,
                                  optimizer=optimizer, loss_scaler=loss_scaler)

    best_so_far = float('inf')
    if global_rank == 0 and args.output_dir is not None:
        log_writer = SummaryWriter(log_dir=args.output_dir)
    else:
        log_writer = None

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    train_stats = test_stats = {}
    for epoch in range(args.start_epoch, args.epochs+1):

        # Save immediately the last checkpoint
        if epoch > args.start_epoch:
            if args.save_freq and epoch % args.save_freq == 0 or epoch == args.epochs:
                save_model(epoch-1, 'last', best_so_far)

        # Test on multiple datasets
        new_best = False
        if (epoch > 0 and args.eval_freq > 0 and epoch % args.eval_freq == 0):
            test_stats = {}
            for test_name, testset in data_loader_test.items():
                stats = test_one_epoch(model, test_criterion, testset,
                                       device, epoch, log_writer=log_writer, args=args, prefix=test_name)
                test_stats[test_name] = stats

                # save best checkpoint measured by loss
                if stats['loss_med'] < best_so_far:
                    best_so_far = stats['loss_med']
                    new_best = True

        # Save more stuff
        write_log_stats(epoch, train_stats, test_stats)

        if epoch > args.start_epoch:
            if args.keep_freq and epoch % args.keep_freq == 0:
                save_model(epoch-1, str(epoch), best_so_far)
            if new_best:
                save_model(epoch-1, 'best', best_so_far)
        if epoch >= args.epochs:
            break  # exit after writing last test to disk

        # Train
        train_stats = train_one_epoch(
            model, train_criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,
            args=args,
            quick_eval_fraction=args.quick_eval_fraction,
            quick_eval_callback=save_quick_eval_model)

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    #save_final_model(args, args.epochs, model_without_ddp, best_so_far=best_so_far)


def build_dataset(dataset, batch_size, num_workers, test=False):
    split = ['Train', 'Test'][test]
    print(f'Building {split} Data loader for dataset: ', dataset)
    loader = get_data_loader(dataset,
                             batch_size=batch_size,
                             num_workers=num_workers,
                             pin_mem=True,
                             shuffle=not (test),
                             drop_last=not (test))

    print(f"{split} dataset length: ", len(loader))
    return loader


# def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                     data_loader: Sized, optimizer: torch.optim.Optimizer,
#                     device: torch.device, epoch: int, loss_scaler,
#                     args,
#                     log_writer=None):
#     assert torch.backends.cuda.matmul.allow_tf32 == True

#     model.train(True)
#     metric_logger = misc.MetricLogger(delimiter="  ")
#     metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.7f}'))
#     header = 'Epoch: [{}]'.format(epoch)
#     accum_iter = args.accum_iter

#     if log_writer is not None:
#         print('log_dir: {}'.format(log_writer.log_dir))

#     if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
#         data_loader.dataset.set_epoch(epoch)
#     if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
#         data_loader.sampler.set_epoch(epoch)

#     optimizer.zero_grad()

#     for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
#         epoch_f = epoch + data_iter_step / len(data_loader)

#         # we use a per iteration (instead of per epoch) lr scheduler
#         if data_iter_step % accum_iter == 0:
#             misc.adjust_learning_rate(optimizer, epoch_f, args)

#         loss_tuple = loss_of_one_batch(batch, model, criterion, device,
#                                        use_amp=bool(args.amp), ret='loss')
#         loss, loss_details = loss_tuple  # criterion returns two values
#         loss_value = float(loss)

#         if not math.isfinite(loss_value):
#             print("Loss is {}, stopping training".format(loss_value), force=True)
#             sys.exit(1)

#         loss /= accum_iter
#         loss_scaler(loss, optimizer, parameters=model.parameters(), update_grad=(data_iter_step + 1) % accum_iter == 0)

#         if (data_iter_step + 1) % accum_iter == 0:
#             optimizer.zero_grad()

#         del loss
#         del batch

#         lr = optimizer.param_groups[0]["lr"]
#         metric_logger.update(epoch=epoch_f)
#         metric_logger.update(lr=lr)
#         metric_logger.update(loss=loss_value, **loss_details)

#         if (data_iter_step + 1) % accum_iter == 0 and ((data_iter_step + 1) % (accum_iter * args.print_freq)) == 0:
#             loss_value_reduce = misc.all_reduce_mean(loss_value)  # MUST BE EXECUTED BY ALL NODES
#             if log_writer is None:
#                 continue
#             """ We use epoch_1000x as the x-axis in tensorboard.
#             This calibrates different curves when batch size changes.
#             """
#             epoch_1000x = int(epoch_f * 1000)
#             log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
#             log_writer.add_scalar('train_lr', lr, epoch_1000x)
#             log_writer.add_scalar('train_iter', epoch_1000x, epoch_1000x)
#             for name, val in loss_details.items():
#                 log_writer.add_scalar('train_'+name, val, epoch_1000x)

#     # gather the stats from all processes
#     metric_logger.synchronize_between_processes()
#     print("Averaged stats:", metric_logger)
#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}




# def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                     data_loader: Sized, optimizer: torch.optim.Optimizer,
#                     device: torch.device, epoch: int, loss_scaler,
#                     args,
#                     log_writer=None):
#     """
#     Trains the model for one epoch.

#     Handles data iteration, loss calculation, backpropagation, optimizer step,
#     and logging. Includes fix for set_epoch and removes duplicate loop.
#     Optionally visualizes computation graph for the first few batches.
#     """
#     assert torch.backends.cuda.matmul.allow_tf32 == True, "TF32 not enabled for matmul"

#     model.train(True) # Set model to training mode

#     # Initialize metric logger for averaging stats
#     metric_logger = misc.MetricLogger(delimiter="  ")
#     metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.7f}'))
#     header = 'Epoch: [{}]'.format(epoch)
#     accum_iter = args.accum_iter # Gradient accumulation steps

#     if log_writer is not None:
#         print('log_dir: {}'.format(log_writer.log_dir))

#     # --- Set epoch for DistributedSampler and/or Dataset ---
#     # Necessary for proper shuffling and data handling across epochs in distributed training
#     # and for datasets like ResizedDataset that require it.
#     # Check both sampler and dataset as either might have the set_epoch method.
#     sampler_set = False
#     if args.distributed: # Typically needed only in distributed mode
#         if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
#              # Check if it's the actual DistributedSampler or a wrapper
#              if isinstance(data_loader.sampler, torch.utils.data.distributed.DistributedSampler):
#                   print(f"Setting DistributedSampler epoch to {epoch}")
#                   data_loader.sampler.set_epoch(epoch)
#                   sampler_set = True
#              else:
#                   print(f"Warning: Found sampler with set_epoch, but it's not DistributedSampler ({type(data_loader.sampler)}). Calling set_epoch anyway.")
#                   try:
#                        data_loader.sampler.set_epoch(epoch)
#                        sampler_set = True
#                   except Exception as e:
#                        print(f"Warning: Failed to call set_epoch on sampler: {e}")

#     # Some datasets (like ResizedDataset) might need set_epoch called directly
#     if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
#         print(f"Setting dataset epoch to {epoch}")
#         try:
#             data_loader.dataset.set_epoch(epoch)
#         except Exception as e:
#              print(f"Warning: Failed to call set_epoch on dataset: {e}")
#     elif not sampler_set:
#          print("Warning: Neither DistributedSampler nor Dataset has set_epoch method. Shuffling might be incorrect in DDP.")
#     # ---------------------------------------------------------

#     optimizer.zero_grad() # Zero gradients at the beginning of the epoch

#     # --- Iterate over the data loader for one epoch ---
#     for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
#         epoch_f = epoch + data_iter_step / len(data_loader) # Fractional epoch for LR scheduling

#         # Adjust learning rate per iteration based on schedule (if using per-iteration scheduler)
#         # Adjust only when performing optimizer step (or at the beginning of accumulation cycle)
#         if data_iter_step % accum_iter == 0:
#             # Assuming misc.adjust_learning_rate handles the scheduling logic
#             misc.adjust_learning_rate(optimizer, epoch_f, args)

#         # --- Calculate loss for the current batch ---
#         # Pass epoch and step for potential visualization control inside loss_of_one_batch
#         loss_tuple = loss_of_one_batch(batch, model, criterion, device,
#                                        use_amp=bool(args.amp), ret='loss',
#                                        epoch=epoch,
#                                        data_iter_step=data_iter_step,
#                                        visualize_limit=4 # Example: visualize first 4 batches
#                                        )
#         # -------------------------------------------

#         # Unpack loss and details
#         # Ensure loss_tuple is always a tuple (loss, details)
#         if not isinstance(loss_tuple, tuple) or len(loss_tuple) != 2:
#              print(f"ERROR: loss_of_one_batch did not return a (loss, details) tuple! Got: {loss_tuple}")
#              # Handle error appropriately, maybe skip batch or exit
#              continue # Skip this batch

#         loss, loss_details = loss_tuple
#         loss_value = float(loss) # Get scalar value for checking and logging

#         # Check for NaN/Inf loss
#         if not math.isfinite(loss_value):
#             print("Loss is {}, stopping training".format(loss_value), force=True)
#             sys.exit(1)

#         # Normalize loss for gradient accumulation
#         loss_for_backward = loss / accum_iter

#         # --- Backpropagation using loss scaler (handles AMP) ---
#         # loss_scaler handles:
#         # 1. Scaling loss if AMP is enabled.
#         # 2. Calling backward() on the (scaled) loss.
#         # 3. Unscaling gradients if AMP is enabled.
#         # 4. Optionally calling optimizer.step() and optimizer.zero_grad() if update_grad is True.
#         update_grad = (data_iter_step + 1) % accum_iter == 0
#         loss_scaler(loss_for_backward, optimizer, parameters=model.parameters(), update_grad=update_grad)
#         # -------------------------------------------------------

#         # Zero gradients only after stepping the optimizer
#         # Note: loss_scaler calls optimizer.step() internally when update_grad=True,
#         # so we only need to zero_grad AFTER the step might have happened.
#         if update_grad:
#             optimizer.zero_grad()

#         # --- Logging ---
#         lr = optimizer.param_groups[0]["lr"] # Get current learning rate
#         # Update smoothed metrics
#         metric_logger.update(epoch=epoch_f)
#         metric_logger.update(lr=lr)
#         # Ensure loss_details is a dict before updating
#         if isinstance(loss_details, dict):
#              metric_logger.update(loss=loss_value, **loss_details) # Log instantaneous loss and details
#         else:
#              metric_logger.update(loss=loss_value)
#              print(f"Warning: loss_details was not a dict: {loss_details}")

#         # Log to TensorBoard periodically
#         # Condition ensures logging happens after optimizer step and at desired frequency
#         if log_writer is not None and update_grad and \
#            ((data_iter_step + 1) // accum_iter) % args.print_freq == 0:
#             # Average loss across processes for logging
#             loss_value_reduce = misc.all_reduce_mean(loss_value) # Ensure misc handles distributed averaging
#             epoch_1000x = int(epoch_f * 1000) # Scale epoch for TensorBoard x-axis

#             log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
#             log_writer.add_scalar('train_lr', lr, epoch_1000x)
#             # log_writer.add_scalar('train_iter', global_step, global_step) # Optional: use global step

#             # Log scalar values from loss_details
#             if isinstance(loss_details, dict):
#                  for name, val in loss_details.items():
#                       # Only log scalar numeric values
#                       if isinstance(val, (int, float)) and not isinstance(val, bool):
#                            log_writer.add_scalar('train_'+name, val, epoch_1000x)
#         # --- End Logging ---

#         # --- Cleanup (optional, helps if memory is tight) ---
#         # Delete tensors that are no longer needed in this iteration
#         try:
#              del loss_tuple, loss, loss_details, loss_for_backward, batch
#         except NameError:
#              pass # Variables might not exist if loop had issues
#         # -----------------------------------------------------

#     # --- End of Epoch ---
#     # Synchronize metrics across all processes
#     metric_logger.synchronize_between_processes()
#     print("Averaged stats for Epoch {}: {}".format(epoch, metric_logger))

#     # Return the averaged stats for the epoch
#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}



# def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
#                     data_loader: Sized, optimizer: torch.optim.Optimizer,
#                     device: torch.device, epoch: int, loss_scaler,
#                     args,
#                     log_writer=None):
#     assert torch.backends.cuda.matmul.allow_tf32 == True

#     model.train(True)
#     metric_logger = misc.MetricLogger(delimiter="  ")
#     metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.7f}'))
#     header = 'Epoch: [{}]'.format(epoch)
#     accum_iter = args.accum_iter

#     if log_writer is not None:
#         print('log_dir: {}'.format(log_writer.log_dir))

#     if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
#         data_loader.dataset.set_epoch(epoch)
#     if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
#         data_loader.sampler.set_epoch(epoch)

#     optimizer.zero_grad()

#     # --- Gradient Check Setup ---
#     gradient_check_done_this_epoch = False # Reset check flag for each epoch

#     for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
#         epoch_f = epoch + data_iter_step / len(data_loader)

#         if data_iter_step % accum_iter == 0:
#             misc.adjust_learning_rate(optimizer, epoch_f, args)

#         # --- Get full result from loss_of_one_batch ---
#         batch_result = loss_of_one_batch(batch, model, criterion, device,
#                                          use_amp=bool(args.amp), ret=None) # Get full dict
#         loss = batch_result['loss']
#         loss_details = batch_result['loss_details']
#         debug_param_state = batch_result.get('debug_param_state', (None, None, None)) # Get debug info
#         # ---------------------------------------------------

#         loss_value = float(loss)

#         if not math.isfinite(loss_value):
#             print("Loss is {}, stopping training".format(loss_value), force=True)
#             # Optionally add more debug info here like loss_details
#             sys.exit(1)

#         loss_for_backward = loss / accum_iter # Scale loss for backward pass if accumulating
#         # If not accumulating, loss_for_backward is just loss

#         # Perform backward pass (inside loss_scaler)
#         loss_scaler(loss_for_backward, optimizer, parameters=model.parameters(),
#                     update_grad=(data_iter_step + 1) % accum_iter == 0)

#         # --- Gradient Check (After backward, Before zero_grad/step if update_grad is True) ---
#         # Check only once per epoch for brevity, and only if a parameter was found
#         if not gradient_check_done_this_epoch and debug_param_state[0] is not None:
#             param_name, param, initial_grad = debug_param_state
#             # Check if the parameter exists and requires gradient
#             if param is not None and param.requires_grad:
#                 print(f"\n--- Gradient Check for '{param_name}' (Epoch {epoch}, Step {data_iter_step}) ---")
#                 current_grad = param.grad
#                 if current_grad is not None:
#                     grad_norm = torch.linalg.norm(current_grad).item()
#                     print(f"  Current Gradient Norm: {grad_norm:.4e}")

#                     # Optionally check difference if initial_grad was captured correctly (might be None initially)
#                     # if initial_grad is not None:
#                     #      grad_diff_norm = torch.linalg.norm(current_grad - initial_grad).item()
#                     #      print(f"  Gradient Difference Norm (vs before step): {grad_diff_norm:.4e}")
#                     #      if grad_diff_norm < 1e-9 and grad_norm > 1e-9 :
#                     #           print("  WARNING: Gradient might not have changed significantly this step!")

#                     if grad_norm < 1e-9: # Check if gradient is vanishingly small
#                         print("  WARNING: Gradient norm is very close to zero!")
#                     if torch.isnan(current_grad).any():
#                          print("  ERROR: Gradient contains NaNs!")
#                     if torch.isinf(current_grad).any():
#                          print("  ERROR: Gradient contains Infs!")
#                 else:
#                     # This should only happen if backward wasn't called or the param isn't part of the graph for this loss
#                     print(f"  ERROR: Gradient for {param_name} is None after backward pass!")
#                     print(f"         Check requires_grad ({param.requires_grad}) or if it's part of the computation graph leading to the loss.")
#                 print("--- End Gradient Check ---\n")
#                 gradient_check_done_this_epoch = True # Perform check only once per epoch

#         # --- Optimizer Step and Gradient Zeroing ---
#         # Note: loss_scaler handles the optimizer step when update_grad is True.
#         # Zero gradients *after* the potential optimizer step if accumulating,
#         # or if update_grad is True.
#         if (data_iter_step + 1) % accum_iter == 0:
#             optimizer.zero_grad()

#         # --- Logging and Cleanup ---
#         del loss # Explicitly delete loss tensor used for backward
#         del batch # Delete batch data

#         lr = optimizer.param_groups[0]["lr"]
#         metric_logger.update(epoch=epoch_f)
#         metric_logger.update(lr=lr)
#         metric_logger.update(loss=loss_value, **loss_details) # Log combined loss and details

#         # Log to TensorBoard
#         if log_writer is not None and (data_iter_step + 1) % accum_iter == 0 and \
#            ((data_iter_step + 1) // accum_iter) % args.print_freq == 0: # Log less frequently if accumulating
#             loss_value_reduce = misc.all_reduce_mean(loss_value)
#             epoch_1000x = int(epoch_f * 1000)
#             log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
#             log_writer.add_scalar('train_lr', lr, epoch_1000x)
#             # log_writer.add_scalar('train_iter', global_step, global_step) # Use global step if preferred
#             for name, val in loss_details.items():
#                 # Avoid logging potentially large tensors or non-scalar details directly
#                 if isinstance(val, (int, float)) and not isinstance(val, bool):
#                      log_writer.add_scalar('train_'+name, val, epoch_1000x)

#     # --- End of Epoch ---
#     metric_logger.synchronize_between_processes()
#     print("Averaged stats for Epoch {}: {}".format(epoch, metric_logger))
#     return {k: meter.global_avg for k, meter in metric_logger.meters.items()}



@torch.no_grad()
def test_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                   data_loader: Sized, device: torch.device, epoch: int,
                   args, log_writer=None, prefix='test'):

    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.meters = defaultdict(lambda: misc.SmoothedValue(window_size=9**9))
    header = 'Test Epoch: [{}]'.format(epoch)

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
        data_loader.dataset.set_epoch(epoch)
    if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
        data_loader.sampler.set_epoch(epoch)

    for _, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        loss_tuple = loss_of_one_batch(batch, model, criterion, device,
                                       use_amp=bool(args.amp), ret='loss')
        loss_value, loss_details = loss_tuple  # criterion returns two values
        metric_logger.update(loss=float(loss_value), **loss_details)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    aggs = [('avg', 'global_avg'), ('med', 'median')]
    results = {f'{k}_{tag}': getattr(meter, attr) for k, meter in metric_logger.meters.items() for tag, attr in aggs}

    if log_writer is not None:
        for name, val in results.items():
            log_writer.add_scalar(prefix+'_'+name, val, 1000*epoch)

    return results

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Sized, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler,
                    args,
                    log_writer=None,
                    quick_eval_fraction=0.0,
                    quick_eval_callback=None):
    assert torch.backends.cuda.matmul.allow_tf32 == True

    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.7f}'))
    header = 'Epoch: [{}]'.format(epoch)
    accum_iter = args.accum_iter

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    if hasattr(data_loader, 'dataset') and hasattr(data_loader.dataset, 'set_epoch'):
        data_loader.dataset.set_epoch(epoch)
    if hasattr(data_loader, 'sampler') and hasattr(data_loader.sampler, 'set_epoch'):
        data_loader.sampler.set_epoch(epoch)

    quick_eval_steps = []
    quick_eval_idx = 0
    if quick_eval_callback is not None and quick_eval_fraction:
        quick_eval_step = max(1, int(round(len(data_loader) * float(quick_eval_fraction))))
        quick_eval_steps = list(range(quick_eval_step, len(data_loader) + 1, quick_eval_step))
        if quick_eval_steps[-1] != len(data_loader):
            quick_eval_steps.append(len(data_loader))
        if misc.is_main_process():
            print(f"[Quick Eval] epoch={epoch}, save at steps {quick_eval_steps[:10]}{'...' if len(quick_eval_steps) > 10 else ''}")

    optimizer.zero_grad()

    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        epoch_f = epoch + data_iter_step / len(data_loader)

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            misc.adjust_learning_rate(optimizer, epoch_f, args)

        loss_tuple = loss_of_one_batch(batch, model, criterion, device,
                                       use_amp=bool(args.amp), ret='loss')
        loss, loss_details = loss_tuple  # criterion returns two values
        loss_value = float(loss)

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value), force=True)
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, parameters=model.parameters(), update_grad=(data_iter_step + 1) % accum_iter == 0)

        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        del loss
        del batch

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(epoch=epoch_f)
        metric_logger.update(lr=lr)
        metric_logger.update(loss=loss_value, **loss_details)

        if quick_eval_idx < len(quick_eval_steps) and (data_iter_step + 1) == quick_eval_steps[quick_eval_idx]:
            epoch_fraction = epoch + (data_iter_step + 1) / len(data_loader)
            quick_eval_callback(epoch, data_iter_step + 1, epoch_fraction)
            quick_eval_idx += 1

        if (data_iter_step + 1) % accum_iter == 0 and ((data_iter_step + 1) % (accum_iter * args.print_freq)) == 0:
            loss_value_reduce = misc.all_reduce_mean(loss_value)  # MUST BE EXECUTED BY ALL NODES
            if log_writer is None:
                continue
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int(epoch_f * 1000)
            log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('train_lr', lr, epoch_1000x)
            log_writer.add_scalar('train_iter', epoch_1000x, epoch_1000x)
            for name, val in loss_details.items():
                log_writer.add_scalar('train_'+name, val, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    main(args)
