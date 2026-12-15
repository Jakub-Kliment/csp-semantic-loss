import argparse
import random
import time
import numpy as np
from torch import optim

from consformer.csptask import GraphColoringTask
from consformer.solvers import ConsFormer
from consformer.criterion import *
from consformer.trainer import Trainer
from analysis import *

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="parsing input arguments", prog='PROG', usage='%(prog)s [options]')

    parser.add_argument("--batch-size", type=int, default=512, required=False)
    parser.add_argument("--epochs", type=int, default=3000, required=False)
    parser.add_argument("--dropout", type=float, default=0.1, required=False)
    parser.add_argument("--optimizer", type=str, choices=["RMSprop", "Adam", "AdamW"],
                        default="AdamW", required=False)
    parser.add_argument("--learning-rate", type=float, default=0.0001, required=False)
    parser.add_argument("--threshold", help="subset selection threshold",
                        #  0.7 means ~30% of variables will be included in the subset
                        type=float, default=0.7, required=False)
    parser.add_argument("--head-count", type=int, default=3, required=False)
    parser.add_argument("--layer-count", type=int, default=1, required=False)
    parser.add_argument("--hidden-size", type=int, default=128, required=False)
    parser.add_argument("--mixing-strategy", type=str, choices=["add", "no"], default="add", required=False)
    parser.add_argument("--ape-dim", type=int, default=1, choices=[0, 1], required=False)
    parser.add_argument("--no-train", action="store_true",
                        help="if present, skip training and do analysis, assuming the model is already trained",
                        required=False)
    parser.add_argument("--rpe", type=str, choices=["learned", "mask", "no"], default="no",
                        help="if present use binary constrain graph as rpe for the attention", required=False)
    parser.add_argument("--no-gumbel", action="store_true",
                        help="if present, use softmax instead of gumbel-softmax for generating the solution")
    parser.add_argument("--tau", type=float, default=0.1, help="(gumbel)softmax temperature")

    parser.add_argument("--vertices", type=int, choices=[50, 100],
                        help="how many vertices should the graph have", default=50, required=False)
    parser.add_argument("--colors-used", type=int, default=5, required=False)
    parser.add_argument("--loss", type=str, choices=["ABSE", "MSE", "Semantic", "SemanticSum"],
                        default="ABSE", required=False)
    parser.add_argument("--lmbda", type=float, default=1.0, help="lambda for semantic loss", required=False)
    parser.add_argument("--load-final", action="store_true", help="load the final model instead of the best model")
    parser.add_argument("--tag", type=str, default="",
                        help="if non-empty, appended to model_name so concurrent runs with the same "
                             "hyperparameters never share saved_models/ or results/ files", required=False)
    parser.add_argument("--seed", type=int, default=None,
                        help="if given, seeds python/numpy/torch (CPU+CUDA); default: unseeded",
                        required=False)
    parser.add_argument("--max-test-instances", type=int, default=None,
                        help="smoke tests only: evaluate on the first N test instances of each size "
                             "(default: all, as in the paper)", required=False)

    return parser.parse_args()


def main():

    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    print(f"SEED {args.seed}", flush=True)

    # model params
    vertices_count = args.vertices
    colors_count = args.colors_used
    input_size = colors_count
    output_size = colors_count
    vocab_size = colors_count

    embedding_size = args.hidden_size
    tf_hidden_size = args.hidden_size
    expand_size = tf_hidden_size
    head_count = args.head_count
    dropout = args.dropout
    num_layers = args.layer_count
    subset_threshold = args.threshold
    mixing_strategy = args.mixing_strategy
    ape_dim = args.ape_dim
    rpe = args.rpe
    tau = args.tau
    no_gumbel = args.no_gumbel

    # training params
    num_epochs = args.epochs
    learning_rate = args.learning_rate
    loss_function_name = args.loss
    optimizer_name = args.optimizer
    batch_size = args.batch_size
    lmbda = args.lmbda

    model_name = f"COL{vertices_count}-{colors_count}-{rpe}rpe-{subset_threshold}-{ape_dim}pe-{mixing_strategy}mixer-{loss_function_name}-lmbda{lmbda}-gumbel{tau}-{optimizer_name}-dropout{dropout}-embed{embedding_size}-{head_count}h{num_layers}l-bs{batch_size}-lr{learning_rate}"

    if args.tag:
        model_name += f"-{args.tag}"

    print("model name: {}".format(model_name))

    loss_functions = {"ABSE": CustomGCOLLossDot,
                      "MSE": CustomGCOLLossDotMSE,
                      "Semantic": lambda: CustomGCOLLossSemantic(lmbda=lmbda),
                      "SemanticSum": lambda: CustomGCOLLossSemanticSum(lmbda=lmbda),
                      }

    optimizer_funcs = {"AdamW": optim.AdamW,
                       "RMSprop": optim.RMSprop,
                       "Adam": optim.Adam,
                       }

    # dataset
    inputs_path_train = f"data/graph_coloring/graphcoloring_{vertices_count}_vert_{colors_count}_color_train.pt"
    inputs_path_test = f"data/graph_coloring/graphcoloring_{vertices_count}_vert_{colors_count}_color_test.pt"

    acc_func = CustomGCOLAccuracy()  # reports # of all-diff satisfied
    loss_func = loss_functions[loss_function_name]()
    graph_col_task = GraphColoringTask(loss_func, acc_func)

    train_loader, test_loader = graph_col_task.get_data_loaders(inputs_path_train,inputs_path_test, batch_size, vertices_count, colors_count)

    model = ConsFormer(input_size=input_size,
                       embedding_size=embedding_size,
                       hidden_size=tf_hidden_size,
                       output_size=output_size,
                       num_heads=head_count,
                       expand_size=expand_size,
                       drop_out=dropout,
                       num_layers=num_layers,
                       vocab_size=vocab_size,
                       subset_threshold=subset_threshold,
                       ape_dim=ape_dim,
                       mixing_strategy=mixing_strategy,
                       rpe=rpe,
                       tau=tau,
                       no_gumbel=no_gumbel,
                       )

    optimizer = optimizer_funcs[optimizer_name](model.parameters(), lr=learning_rate)
    scheduler = None

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        csp_task=graph_col_task,
        device=device,
        train_loader=train_loader,
        test_loader=test_loader,
        num_epochs=num_epochs,
        optimizer=optimizer,
        scheduler=scheduler,
        learning_rate=learning_rate,
        log_interval=10,
        model_name=model_name,
    )

    if not args.no_train:
        t0 = time.time()
        trainer.train()
        print(f"TRAINING TIME {time.time() - t0:.1f} s for {num_epochs} epochs", flush=True)

    model_to_load = f"saved_models/{model_name}_final" if args.load_final else f"saved_models/{model_name}_best"
    trainer.model.load_state_dict(torch.load(model_to_load, map_location=device, weights_only=True))

    if colors_count == 5:
        vertices_test = [50, 100]
    elif colors_count == 10:
        vertices_test = [100, 200]

    t0 = time.time()
    run_analysis_graph_coloring(trainer, colors_count, vertices_test, max_instances=args.max_test_instances)
    print(f"ANALYSIS TIME {time.time() - t0:.1f} s", flush=True)
    import pandas as pd
    res = pd.read_csv(f"results/{model_name}_1")
    for _, r in res.iterrows():
        print(f"GCOL RESULT {r['dataset_name']} timeout={r['test_timeout']} "
              f"success={r['correct_instances']:.6f} iters={r['iters_used']:.1f}", flush=True)
    print("ANALYSIS COMPLETE", flush=True)

if __name__ == '__main__':
    main()