import os
import argparse


# Set it correctly for distributed training across nodes
NNODES = 1
NODE_RANK = 0
MASTER_ADDR = '127.0.0.1'
MASTER_PORT = 1623  # 0~65536
NPROC_PER_NODE = 4  # e.g. 4 gpus

print("NNODES, ", NNODES)
print("NODE_RANK, ", NODE_RANK)
print("MASTER_ADDR, ", MASTER_ADDR)
print("MASTER_PORT, ", MASTER_PORT)
print("NPROC_PER_NODE, ", NPROC_PER_NODE)


def get_dist_launch(args):
    if args.dist == 'f4':
        return "CUDA_VISIBLE_DEVICES=0,1,2,3 WORLD_SIZE=4 python3 -m torch.distributed.run --nproc_per_node=4 " \
               "--nnodes={:} --node_rank={:} " \
               "--master_addr={:} --master_port={:} ".format(NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT)
    elif args.dist == 'f2':
        return "CUDA_VISIBLE_DEVICES=0,1 WORLD_SIZE=2 python3 -m torch.distributed.run --nproc_per_node=2 " \
               "--nnodes={:} --node_rank={:} " \
               "--master_addr={:} --master_port={:} ".format(NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT)
    elif args.dist.startswith('gpu'):  # use one gpu, --dist "gpu0"
        num = int(args.dist[3:])
        return "CUDA_VISIBLE_DEVICES={:} WORLD_SIZE=1 python3 -m torch.distributed.run --nproc_per_node=1 " \
               "--nnodes={:} --node_rank={:} " \
               "--master_addr={:} --master_port={:} ".format(num, NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT)
    else:
        raise ValueError


def run(args):
    args.config = 'configs/' + args.task + '.yaml'
    print(args.task, args.config)

    dist_launch = get_dist_launch(args)
    
    # 构建命令行参数字符串
    cmd = (f"{dist_launch} Search.py --config {args.config} --task {args.task} "
           f"--output_dir {args.output_dir} --checkpoint {args.checkpoint} "
           f"--bs {args.bs} --epo {args.epo} --lr {args.lr} --seed {args.seed} "
           f"--copula_family {args.copula_family} --copula_K {args.copula_K} "
           f"--copula_loss_scale {args.copula_loss_scale} "
           f"{'--evaluate' if args.evaluate else ''}")
    
    print(f"Running command: {cmd}")
    os.system(cmd)



if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', default='tpas', type=str)
    parser.add_argument('--dist', default='gpu1', type=str, help="see func get_dist_launch for details")
    parser.add_argument('--output_dir', default='out/tpas_new', type=str, help='local path')
    parser.add_argument('--checkpoint', default='checkpoint/x2vlm_base_1b.th', type=str) #16m_base_model_state_step_199999.th #coco: checkpoint_9.pth
    parser.add_argument('--bs', default=0, type=int, help="mini batch size")
    parser.add_argument('--epo', default=0, type=int, help="epoch")
    parser.add_argument('--lr', default=0.0, type=float)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--evaluate', action='store_true', help="directly evaluation")
    
    
    parser.add_argument('--copula_family', default='Gaussian', type=str, 
                        choices=['Gaussian', 'Gumbel', 'Clayton', 'Frank'])
    parser.add_argument('--copula_K', default=16, type=int)
    parser.add_argument('--copula_loss_scale', default=0.05, type=float)
    
    args = parser.parse_args()

    run(args)
