import numpy as np
import torch


def classification_metrics(truth, predicted):
    truth = np.asarray(truth, dtype=int); predicted = np.asarray(predicted, dtype=int)
    cm = np.bincount(3*truth+predicted, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(0), out=np.zeros(3), where=cm.sum(0) > 0)
    recall = np.divide(tp, cm.sum(1), out=np.zeros(3), where=cm.sum(1) > 0)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(3), where=precision+recall > 0)
    return dict(n=len(truth), correct=int(tp.sum()), accuracy=float(tp.sum()/len(truth)),
                macro_f1=float(f1.mean()), balanced_accuracy=float(recall.mean()),
                precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(),
                matrix=cm.tolist(), class_order=['Normal', 'Non-COVID', 'COVID-19'])


def segmentation_scores(probability, truth, threshold=.5):
    pred = probability >= threshold
    truth = truth >= .5
    axes = tuple(range(1, pred.ndim))
    inter = (pred & truth).sum(axes).double()
    a = pred.sum(axes).double(); b = truth.sum(axes).double()
    total = a+b
    dice = torch.where(total > 0, 2*inter/total.clamp_min(1), torch.ones_like(total))
    union = a+b-inter
    iou = torch.where(union > 0, inter/union.clamp_min(1), torch.ones_like(total))
    return dice, iou, a, b, inter


def segmentation_loss(probability, truth):
    # FP32 reductions and BCE remain stable when the forward pass uses bfloat16.
    p = probability.float().clamp(1e-6, 1-1e-6)
    y = truth.float()
    bce = torch.nn.functional.binary_cross_entropy(p, y)
    axes = (1, 2, 3)
    dice = (2*(p*y).sum(axes)+1.)/(p.sum(axes)+y.sum(axes)+1.)
    return .5*bce+.5*(1-dice.mean())
