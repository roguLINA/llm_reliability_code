import os 
import re
import copy
import multiprocessing

import numpy as np
import pandas as pd
import random as rn

import matplotlib.pyplot as plt

from tqdm import tqdm

from . import utils
from . import extraction
from . import generate

import torch
import torch.nn as nn

import numpy as np
from sklearn.preprocessing import StandardScaler



def convert_to_TFPN(labels, preds):
    """ Convert labels and predictions to TP, FP, TN, FN
    """
    TP = ((labels == 0) & (preds == 0)).sum().item()
    TN = ((labels == 1) & (preds == 1)).sum().item()
    FP = ((labels == 1) & (preds == 0)).sum().item()
    FN = ((labels == 0) & (preds == 1)).sum().item()
    return TP, FP, TN, FN

def measure_metrics(TP, FP, TN, FN, metric='acc'):

    metric = metric.lower()

    try:
        if metric in ['bac', 'ba']:
            return (TP / (TP + FN) +TN / (TN + FP)) / 2
        elif metric in ['acc', 'accuracy']:
            return (TP + TN) / (TP + FN + TN + FP)
        elif metric == 'f1':
            return 2 * TP / (2 * TP + FN + FP)
        elif metric == 'npv':
            return TN / (TN + FN)
        elif metric == 'ppv':
            return TP / (TP + FP)
        elif metric == 'tpr':
            return TP / (TP + FN)
        elif metric == 'tnr':
            return TN / (TN + FP)
        else:
            raise ValueError(f"Unknown metric: {metric}")

    except ZeroDivisionError:
        return np.nan

def find_thresholds(x, y):

    # Define set of unique values
    thresholds = torch.unique(torch.concatenate([x, y]))

    # add borders
    if thresholds[0] > 0:
        a = thresholds[0] * 0.9999
    else:
        a = thresholds[0] * 1.0001

    if thresholds[-1] < 1:
        b = thresholds[-1] * 1.0001
    else:
        b = thresholds[-1] * 0.9999

    # construct thresholds to search
    thresholds = torch.concatenate([
        torch.tensor([a]).to(x.device), 
        (thresholds[0:-1] + thresholds[1:]) / 2,
        torch.tensor([b]).to(x.device),
    ])

    return thresholds

def find_metric_threshold(x, y, metric='acc', return_tfpn=False, thresholds=None):
    """ Classification with one input attribute via searching for the bases threshold

    Based on the OneDClass function from the AI-corretor-probabilities
    https://github.com/Mirkes/AI-corrector-probabilities/tree/main
    """
    assert (x.ndim==1) and (y.ndim==1)

    inverted = False

    # Define numbers of cases
    pos = len(x)
    neg = len(y)
    tot = pos + neg

    # find thresholds
    if thresholds is None:
        thresholds = find_thresholds(x, y)

    # calculate TP, TN, FP, FN
    TPs = (x[:, None] <  thresholds).sum(dim=0) 
    TNs = (y[:, None] >  thresholds).sum(dim=0)  

    if torch.mean(x) > torch.mean(y):
        TPs = pos - TPs
        TNs = neg - TNs

        inverted = True

    FPs = neg - TNs         
    FNs = pos - TPs    

    if return_tfpn:
        return TPs, FPs, TNs, FNs, thresholds, inverted
    
    # calculate error measure
    errors = 1 - measure_metrics(TPs, FPs, TNs, FNs, metric=metric)

    # find the best threshold
    bestErr, best_idx = torch.min(errors, dim=0)  
    bestT = thresholds[best_idx]           

    return bestT.item(), bestErr.item()    


def eval_metric_thresholds(x, y, thresholds, metric='acc', inverted=False, return_tfpn=False):
    """ Evaluate metric thresholds for given x and y.
    """
    assert (x.ndim==1) and (y.ndim==1)

    if type(thresholds) is np.ndarray:
        thresholds = torch.from_numpy(thresholds)

    if type(x) is np.ndarray:
        x = torch.from_numpy(x)
        y = torch.from_numpy(y)

    # Define numbers of cases
    pos = len(x)
    neg = len(y)
    tot = pos + neg

    # calculate TP, TN, FP, FN
    TPs = (x[:, None] <  thresholds).sum(dim=0) 
    TNs = (y[:, None] >  thresholds).sum(dim=0)  

    if inverted:
        TPs = pos - TPs
        TNs = neg - TNs

    FPs = neg - TNs         
    FNs = pos - TPs    

    if return_tfpn:
        return TPs, FPs, TNs, FNs

    # calculate error measure
    errors = 1 - measure_metrics(TPs, FPs, TNs, FNs, metric=metric)
    return errors


def _torch_fisher_worker(X, Y, metric, device, return_projs):
    """Worker function for torch_fisher that can be run in a separate process."""
    # Check minimum samples
    if X.shape[0] < 2 or Y.shape[0] < 2:
        raise ValueError(f"Need at least 2 samples per class. Got X: {X.shape[0]}, Y: {Y.shape[0]}")
    
    # Check data size and warn if very large
    n_samples = X.shape[0] + Y.shape[0]
    n_features = X.shape[1]
    
    if n_samples * n_features > 1e8:  # 100M elements
        print(f"Warning: Large dataset ({n_samples} samples, {n_features} features). Fisher discriminant may take a long time.")

    X_dev = X.to(device)
    Y_dev = Y.to(device)

    # Calculate means
    x_mean = torch.mean(X_dev, dim=0)
    y_mean = torch.mean(Y_dev, dim=0)
    
    # Check if means are identical
    mean_diff = y_mean - x_mean
    if torch.allclose(mean_diff, torch.zeros_like(mean_diff), atol=1e-10):
        raise ValueError("Class means are identical - cannot compute Fisher discriminant")

    # Calculate covariance matrices
    # This is often the bottleneck for large datasets
    u_cov = torch.cov(Y_dev.T)
    n_cov = torch.cov(X_dev.T)

    # Matrix correction for degenerated case
    m = u_cov + n_cov
    
    # More robust regularization
    diag_max = torch.abs(torch.diag(m)).max()
    if diag_max < 1e-10:  # Handle near-zero diagonal case
        regularization = 1e-6 * torch.eye(x_mean.shape[0]).to(device)
    else:
        regularization = 0.001 * diag_max * torch.eye(x_mean.shape[0]).to(device)
    
    m = m + regularization

    # Calculate Fisher directions
    try:
        direction = torch.linalg.solve(m, mean_diff.float())
    except torch.linalg.LinAlgError:
        print("Warning: Singular matrix in Fisher discriminant. Using pseudo-inverse.")
        direction = torch.linalg.pinv(m) @ mean_diff.float()
    
    d = torch.sqrt(torch.sum(direction**2))
    assert d >= torch.mean(torch.abs(y_mean)) * 1.e-5
    
    # Check for zero or NaN direction
    if d < 1e-10 or torch.isnan(d):
        raise ValueError(f"Invalid direction norm: {d}. Direction may be zero or contain NaN.")


    # normalise direction
    direction = direction / d

    proj_x = torch.matmul(X_dev.float(), direction)
    proj_y = torch.matmul(Y_dev.float(), direction)
    
    if return_projs:
        return proj_x.cpu(), proj_y.cpu(), direction.cpu()

    bestT, bestErr = find_metric_threshold(proj_x, proj_y, metric=metric)
    return bestT, bestErr, direction.cpu()


def torch_fisher(X, Y, metric='BA', device='cuda', return_projs=False):
    """
    Calculate Fisher's discriminant direction, project all data points onto
    this direction, select the optimal threshold for specified accuracy measure

    Bassed on the original fisher function from AI-corretor-probabilities
    https://github.com/Mirkes/AI-corrector-probabilities/tree/main
    
    Args:
        X: First set of data points
        Y: Second set of data points  
        metric: Accuracy metric to optimize ('BA', 'acc', 'f1', etc.)
        device: Device to run computations on
        return_projs: If True, return projections instead of threshold
    
    Returns:
        If return_projs is True: proj_x, proj_y, direction
        Otherwise: bestT, bestErr, direction
    """
    return _torch_fisher_worker(X, Y, metric, device, return_projs)


def fisher_predict(x, y, direction, threshold, merge=True, device='cuda'):

    x = x.to(device)
    y = y.to(device)

    # Assess this model for test set
    x_score = torch.matmul(x, direction.to(x.dtype))
    y_score = torch.matmul(y, direction.to(x.dtype))

    x_pred = torch.zeros(x.shape[0])
    y_pred = torch.ones(y.shape[0])

    x_pred[x_score >= threshold] = 1
    y_pred[y_score < threshold] = 0

    if not merge:
        return x_pred, y_pred

    data = torch.cat([x, y], dim=0)
    labels = torch.cat([torch.zeros(x.shape[0]), torch.ones(y.shape[0])], dim=0)
    preds = torch.cat([x_pred, y_pred], dim=0)
    return data, labels, preds


def inverse_cdf(ordered_scores, delta):
    """ 
    This function calculate pseudo inverse of empirical cumulative density
    function for set sets and for fraction of rejected (smaller than) delta.

    Based on the inverseCDF function from the AI-corretor-probabilities
    https://github.com/Mirkes/AI-corrector-probabilities/tree/main
    """    
    # Position is one less than number of elements
    j = int(np.floor(delta * len(ordered_scores)) - 1)
    if j < 1:
        res = ordered_scores[0] - 0.001 * ordered_scores[0].abs()
    elif j > len(ordered_scores) - 2:
        res = ordered_scores[-1] + 0.001 * abs(ordered_scores[-1])
    else:
        res = (ordered_scores[j] + ordered_scores[j + 1]) / 2

    return res.cpu().item()

def rho(a, d):
    """
    Calculate function rho - formula (9) of journal paper

    Based on the rho function from the AI-corretor-probabilities
    https://github.com/Mirkes/AI-corrector-probabilities/tree/main
    """
    eps = torch.linspace(0, a, 1000)
    buff = (a - eps) * (1 - 2 * torch.exp(-2  * d * (eps**2)))
    return max(buff.max().item(), 0)


def psi(a, d):
    """
    Calculate function psi - formula (10) of paper

    Based on the psi function from the AI-corretor-probabilities
    https://github.com/Mirkes/AI-corrector-probabilities/tree/main
    """
    # Interval in which we want to ftmp inf / sup of rho and psi
    eps = torch.linspace(0, 1 - a, 1000)
    # Calculate function
    buff = 2 * torch.exp(-2 * (eps**2) * d) + eps + a
    return min(buff.min().item(), 1)


def phi(a, d):
    # Interval in which we want to ftmp inf / sup of rho and psi
    eps = torch.linspace(0, 1 - a, 1000)

    buff0 = a + eps
    c0 = min(buff0.min().item(), 1)

    buff1 = 2 * torch.exp(-2 * (eps**2) * d) 
    c1 = max(buff1.max().item(), 0)

    return c0 + c1


def rho_batch(a_array, d_array, n_eps=1000):
    """Batch processing version of rho
    """
    if type(d_array) in [int, float]:
        d_array = np.full(a_array.shape, d_array)

    a_array = np.asarray(a_array).reshape(-1, 1)
    d_array = np.asarray(d_array).reshape(-1, 1)
    
    # Create uniform grid and scale by each a
    eps_uniform = np.linspace(0, 1, n_eps).reshape(1, -1)
    eps = a_array * eps_uniform  # Shape: (n_thresholds, n_eps)
    
    # Compute buff for all thresholds at once
    buff = (a_array - eps) * (1 - 2 * np.exp(-2 * d_array * (eps**2)))
    
    # Take maximum along eps dimension
    results = np.maximum(buff.max(axis=1), 0)
    return results

def psi_batch(a_array, d_array, n_eps=1000):
    """Batch processing version of psi
    """
    if type(d_array) in [int, float]:
        d_array = np.full(a_array.shape, d_array)
        
    a_array = np.asarray(a_array).reshape(-1, 1)
    d_array = np.asarray(d_array).reshape(-1, 1)
    
    # Create epsilon grid for each (1-a) value
    eps_uniform = np.linspace(0, 1, n_eps).reshape(1, -1)
    eps = (1 - a_array) * eps_uniform  # Shape: (n_thresholds, n_eps)
    
    # Compute buff for all thresholds at once
    buff = 2 * np.exp(-2 * (eps**2) * d_array) + eps + a_array
    
    # Take minimum along eps dimension
    results = np.minimum(buff.min(axis=1), 1)
    return results


def build_calibrators(
        data,
        labels,
        preds,
        delta = None,
        metric='acc',
        device='cuda',
    ):
    """ Build calibrators for the given data, labels and predictions.

    Based on the RejectAcceptModel class from the AI-corretor-probabilities
    https://github.com/Mirkes/AI-corrector-probabilities/tree/main    
    """

    results = {k:[] for k in ['directions', 'tp_projs', 'fp_projs', 'thresholds', 'error'] \
        + ['delta', 'delta_A', 'rejection_th', 'low_bound_reject', 'up_bound_reject', 'low_bound_accept', 'up_bound_accept']}

    # prepare for each class
    for c in np.unique(labels):
        
        mask_pred  = (preds == c)
        mask_label = (labels == c)

        # set of cases correctly recognised as class k
        tp_subset = data[mask_pred & mask_label, :]
        if len(tp_subset) == 0:
            raise ValueError(f"Empty tp subset for class {c}")

        # set of cases wrongly recognised as class k
        fp_subset = data[mask_pred & ~mask_label, :]
        if len(fp_subset) == 0:
            raise ValueError(f"Empty fp subset for class {c}")

        # construct fisher
        best_th, error, direct = torch_fisher(fp_subset, tp_subset, metric=metric)
        results['directions'].append(direct)
        results['thresholds'].append(best_th)
        results['error'].append(error)

        tp_projs = torch.matmul(tp_subset, direct.to(tp_subset.dtype)) 
        fp_projs = torch.matmul(fp_subset, direct.to(tp_subset.dtype)) 

        # sort values
        tp_projs, _ = torch.sort(tp_projs) 
        fp_projs, _ = torch.sort(fp_projs) 
        results['tp_projs'].append(tp_projs) # sp
        results['fp_projs'].append(fp_projs) # sm
        

    for c in np.unique(labels):

        k = int(c)

        m_tp = len(results['tp_projs'][k]) # sp
        m_fp = len(results['fp_projs'][k]) # sm

        if delta is None:
            delta = torch.sum(results['fp_projs'][k] < results['thresholds'][k]) / m_fp
            delta = delta.item()

        # fraction of false positives to reject
        results['delta'].append(delta)

        # find rejection threshold
        rejection_th = inverse_cdf(results['fp_projs'][k], delta)
        results['rejection_th'].append(rejection_th)

        # fraction of true positives to accept
        delta_A = torch.sum(results['tp_projs'][k] < rejection_th) / m_tp
        delta_A = delta_A.item()
        results['delta_A'].append(delta_A)

        # lower bound of correct rejection (equation (8) in journal paper)
        low_bonud_reject = rho(delta, m_fp)
        results['low_bound_reject'].append(low_bonud_reject)

        # upper bound of correct rejection (equation (8) in journal paper)
        up_bound_reject = psi(delta, m_fp)
        results['up_bound_reject'].append(up_bound_reject)

        # lower bound of correct acceptance (equation (7) in journal paper)
        low_bound_accept = 1 - psi(delta_A, m_tp)
        results['low_bound_accept'].append(low_bound_accept)

        # upper bound of correct acceptance (equation (7) in journal paper)
        up_bound_accept = 1 - rho(delta_A, m_tp)
        results['up_bound_accept'].append(up_bound_accept)

    return results


def after_rejection(
        data,
        labels,
        preds,
        directions,
        rejection_ths,
        metric = 'acc',
    ):
    """
    Find rejection count, labels and predictions (not same order) after rejection
    """
    scores0 = torch.matmul(data[preds==0], directions[0].to(data.dtype))
    reject0 = scores0 <= rejection_ths[0]
    reject_count0 = reject0.sum().item()

    scores1 = torch.matmul(data[preds==1], directions[1].to(data.dtype))
    reject1 = scores1 <= rejection_ths[1]
    reject_count1 = reject1.sum().item()

    p = torch.cat([
        preds[preds==0][~reject0.cpu()],
        preds[preds==1][~reject1.cpu()]
    ], dim=0).cpu().numpy()

    l = torch.cat([
        labels[preds==0][~reject0.cpu()],
        labels[preds==1][~reject1.cpu()]
    ], dim=0).cpu().numpy()

    m =  measure_metrics(*convert_to_TFPN(l, p), metric=metric)
    return l, p, [reject_count0, reject_count1], m



def fisher_n_calibrators(
        train_x, train_y, 
        val_x, val_y, 
        test_x=None, test_y=None,
        delta = None, 
        metric = 'acc',
        device = 'cuda',
        direction = None,
        bestT = None,
        cache_data = False,
        verbose = True,
    ):

    train_x = torch.unique(train_x, dim=0)
    train_y = torch.unique(train_y, dim=0)
    val_x = torch.unique(val_x, dim=0)
    val_y = torch.unique(val_y, dim=0)
    if test_x is not None:
        test_x = torch.unique(test_x, dim=0)
        test_y = torch.unique(test_y, dim=0)

    if direction is None:
        bestT, bestErr, direction = torch_fisher(train_x, train_y, metric=metric)

    train_data, train_labels, train_preds = fisher_predict(
        train_x, train_y, direction, bestT, merge=True)
    val_data, val_labels, val_preds = fisher_predict(
        val_x, val_y, direction, bestT, merge=True)

    train_metric = measure_metrics(
        *convert_to_TFPN(train_labels, train_preds), metric = metric)
    if verbose: print('train metric:', train_metric)


    results = build_calibrators(
            val_data,
            val_labels,
            val_preds,
            delta = delta,
            metric = metric,
            device = device,
        )

    ws = torch.stack([direction] + results['directions'])
    bs = torch.tensor([bestT] + results['rejection_th']).to(device)

    results['ws'] = ws
    results['bs'] = bs

    results['before_rejection'] = {}
    results['before_rejection']['train'] = train_metric
    results['before_rejection']['val'] = measure_metrics(
        *convert_to_TFPN(val_labels, val_preds), metric = metric)

    train_l, train_p, train_reject_counts, train_m = after_rejection(
        train_data, train_labels, train_preds, 
        results['directions'], results['rejection_th'], metric = metric)
    val_l, val_p, val_reject_counts, val_m = after_rejection(
        val_data, val_labels, val_preds, 
        results['directions'], results['rejection_th'], metric = metric)

    results['after_rejection'] = {}
    results['after_rejection']['train'] = train_m 
    results['after_rejection']['val'] = val_m

    results['reject_counts'] = {}
    results['reject_counts']['train'] = train_reject_counts
    results['reject_counts']['val'] = val_reject_counts 

    if (test_x is not None) and (test_y is not None):   
        test_data, test_labels, test_preds = fisher_predict(
            test_x, test_y, direction, bestT, merge=True)

        results['before_rejection']['test'] = measure_metrics(
            *convert_to_TFPN(test_labels, test_preds), metric = metric)

        test_l, test_p, test_reject_counts, test_m = after_rejection(
            test_data, test_labels, test_preds, 
            results['directions'], results['rejection_th'], metric = metric)

        results['after_rejection']['test'] = test_m
        results['reject_counts']['test'] = test_reject_counts

    if cache_data:
        results['train_data'] = train_data
        results['train_labels'] = train_labels
        results['train_preds'] = train_preds    

        results['val_data'] = val_data
        results['val_labels'] = val_labels
        results['val_preds'] = val_preds

        if (test_x is not None) and (test_y is not None):
            results['test_data'] = test_data
            results['test_labels'] = test_labels
            results['test_preds'] = test_preds

    return results



def set_measure_metrics(
        train_x, train_y,
        val_x, val_y,
        test_x=None, test_y=None,
        direction = None,
        threshold = None,
        metric = 'acc',
    ):

    train_data, train_labels, train_preds = fisher_predict(
        train_x, train_y, direction, threshold, merge=True)
    val_data, val_labels, val_preds = fisher_predict(
        val_x, val_y, direction, threshold, merge=True)

    metrics = {}

    metrics['train'] = measure_metrics(
        *convert_to_TFPN(train_labels, train_preds), metric = metric)
    metrics['val'] = measure_metrics(
        *convert_to_TFPN(val_labels, val_preds), metric = metric)

    if (test_x is not None) and (test_y is not None):   
        test_data, test_labels, test_preds = fisher_predict(
            test_x, test_y, direction, threshold, merge=True)

        metrics['test'] = measure_metrics(
            *convert_to_TFPN(test_labels, test_preds), metric = metric)

    return metrics


def scores_to_bound(thresholds, bound_probs, scores, return_th=False):
    """
    This function finds the closest bound probabilities for given scores
    based on the provided thresholds and bound probabilities.

    Args:
        thresholds (np.ndarray): Array of thresholds.
        bound_probs (np.ndarray): Array of bound probabilities corresponding to the thresholds.
        scores (np.ndarray): Array of scores for which to find the closest bound probabilities.

    Returns:
        np.ndarray: Array of bound probabilities corresponding to the closest thresholds for each score.
    """

    # Find insertion points using binary search
    indices = np.searchsorted(thresholds, scores)

    # Create arrays for boundary handling
    indices_left = np.maximum(indices - 1, 0)
    indices_right = np.minimum(indices, len(thresholds) - 1)

    # Compute distances to left and right thresholds
    dist_left = np.abs(scores - thresholds[indices_left])
    dist_right = np.abs(scores - thresholds[indices_right])

    # Choose the closer threshold
    final_indices = np.where(dist_left <= dist_right, indices_left, indices_right)

    # Get corresponding bound_probs values
    corresponding_bound_probs = bound_probs[final_indices]

    if return_th:
        corresponding_thresholds = thresholds[final_indices]
        return corresponding_thresholds, corresponding_bound_probs

    return corresponding_bound_probs


def table_correction(results, verbose=True):
    df = pd.DataFrame(data={k:results[k] for k in ['rejection_th', 'delta', 'delta_A', 'low_bound_reject', 'up_bound_reject', 'low_bound_accept', 'up_bound_accept']})
    if verbose: 
        print('\nCorrection Metrics\n------------------')
        print(df)
    return df

def table_metrics(
        results, 
        before_label='before_rejection', 
        after_label='after_rejection', 
        verbose=True
    ):
    table_data = {}
    for k in results[before_label]:

        if k not in table_data:
            table_data[k] = [
                results[before_label][k],
                results[after_label][k],
                results[after_label][k] - results[before_label][k],
            ]
    
    df = pd.DataFrame(data=table_data, index=[before_label, after_label, 'difference']).T
    if verbose: 
        print('\nMetrics\n-------')
        print(df)
    return df


def fisher_normalise(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        Xz_test: np.ndarray | None = None,
        whiten: bool = True,
        eps: float = 1e-10,
    ):
    """
    Normalise input for Fisher's linear discriminant.

    Parameters
    ----------
    X_train : (n_samples, n_features) training matrix
    y_train : (n_samples,) class labels
    X_val   : matrix to transform with the same parameters (optional)
    whiten  : if True, apply pooled within-class whitening
    eps     : ridge added to eigenvalues for numerical stability

    Returns
    -------
    Xn_train : z-scored (and optionally whitened) training data
    Xn_val   : transformed validation/test data or None
    scaler   : fitted sklearn StandardScaler
    W        : whitening matrix (identity if whiten == False)
    """
    # 1. z-score scaling
    scaler = StandardScaler()
    Xz_train = scaler.fit_transform(X_train)
    Xz_val   = scaler.transform(X_val) if X_val is not None else None
    Xz_test  = scaler.transform(Xz_test) if Xz_test is not None else None

    if not whiten:
        return Xz_train, Xz_val, Xz_test, scaler, np.eye(X_train.shape[1])

    # 2. pooled within-class covariance S_w
    classes = np.unique(y_train)
    n_feat  = X_train.shape[1]
    Sw      = np.zeros((n_feat, n_feat))

    for c in classes:
        Xc = Xz_train[y_train == c]
        Sw += np.cov(Xc, rowvar=False, bias=False) * (len(Xc) - 1)
    Sw /= (len(X_train) - len(classes))            # pooled estimate

    # 3. whitening matrix S_w^{-1/2}
    eigvals, eigvecs = np.linalg.eigh(Sw)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(eigvals + eps))
    W = eigvecs @ D_inv_sqrt @ eigvecs.T

    # 4. apply whitening
    Xn_train = Xz_train @ W
    Xn_val   = Xz_val   @ W if X_val is not None else None
    Xn_test  = Xz_test  @ W if Xz_test is not None else None
    return Xn_train, Xn_val, Xn_test, scaler, W


def find_closest_indices_batch(tensors, values):
    """
    Find closest indices for multiple tensors and values in parallel
    
    Args:
        tensors: (batch_size, array_length) tensor
        values: (batch_size,) tensor of target values
    
    Returns:
        (batch_size,) tensor of indices
    """
    # Reshape values to broadcast: (batch_size, 1)
    values = values.unsqueeze(1)

    # Compute absolute differences: (batch_size, array_length)
    diffs = torch.abs(tensors - values)

    # Find indices of minimum values along dimension 1
    indices = torch.argmin(diffs, dim=1)

    return indices


def find_token_files(path, layer_name='lm_head-in', files_limit=None):

    folders = os.listdir(path)

    files = []

    for folder in tqdm(folders, desc='Processing train folders'):

        files += [
            os.path.join(path, folder, layer_name, f) \
                for f in os.listdir(os.path.join(path, folder, layer_name)) \
                    if f.endswith('.pkl')
        ]

    files = np.array(files)
    print('Number of files:', len(files))

    tokens = np.array([
        int(os.path.basename(f).split('.pkl')[0].split('token_')[-1]) \
            for f in tqdm(files)])

    unique_tokens = np.unique(tokens)

    token_files = {
        token: files[tokens == token]\
            for token in tqdm(unique_tokens, desc='Finding token files')
    }

    if files_limit is not None:
        for token in token_files:
            if len(token_files[token]) > files_limit:
                indices = np.random.choice(
                    len(token_files[token]), 
                    size = files_limit, 
                    replace = False
                )
                token_files[token] = np.array(token_files[token])[indices]

    return token_files



class TokenCorrecter:

    def __init__(
            self, 
            data = None, 
            scores = None, 
            masks = None,
            deltas = np.linspace(0, 1, 20000),
            cache_file: str = None,
            verbose: bool = False,
            device: str = 'cuda'
        ):

        self.data = data        # features for each token
        self.scores = scores    # scores for each token
        self.masks = masks      # labels for match/mismatch
        self.deltas = deltas    # delta values for rejection/acceptance thresholds
        self.verbose = verbose
        self.cache_file = cache_file                  # file to save/load cache
        self.device = device

        self.cache = {} # cache for storing results

         # find projections for true positives and false positives
        if (self.data is None) or (self.scores is None):
            self._find_projections() 
            if self.verbose: print('Found projections for true positives and false positives.')
        elif self.cache_file:
            self.load_cache()
        else:
            raise ValueError("Either provide data and scores or a cache file.")

    def _find_projections(self):
        """
        Find projections for true positives and false positives. 
        Either build fisher discriminant or use precomputed scores.
        """
        if self.scores is None:

            if self.verbose: print("Building Fisher's discriminant...")

            # find set of cases correctly/wrongly recognised as specific token k
            tp_subset = self.data[ self.masks].float()
            fp_subset = self.data[~self.masks].float()

            # build calibrator fisher and find projections
            tp_projs, fp_projs, self.cache['direction'] = \
                torch_fisher(
                    tp_subset, 
                    fp_subset, 
                    return_projs = True, 
                    device = self.device
                )
        else:
            
            if self.verbose: print("Using precomputed scores...")

            tp_projs = self.scores[ self.masks]
            fp_projs = self.scores[~self.masks]

        # sort values
        self.cache['tp_projs'], _ = torch.sort(tp_projs) 
        self.cache['fp_projs'], _ = torch.sort(fp_projs) 

        # number of TP and FPs
        self.cache['m_tp'] = len(tp_projs)
        self.cache['m_fp'] = len(fp_projs)

        # for adjustment (1) P(F(u)=l_j, l=l_j)
        self.cache['prob_match'] = np.mean(self.masks)

    def eval_alg1(self):
        """ Evaluate Algorithm 1 of "Coping with Errors" paper (Type I errors - FPs).
        """
        if self.verbose: print("Evaluating Algorithm 1...")

        alg_cache = {}

        # rejection thresholds
        rejection_ths = np.array([
            inverse_cdf(self.cache['fp_projs'], d) for d in self.deltas])

        # fraction of true positives to accept
        delta_As = np.array([
            (torch.sum(self.cache['tp_projs'] <= rejection_th) / self.cache['m_tp']).item() \
                for rejection_th in rejection_ths])

        # lower and upper bound of correct rejection (Eqn 8 in journal paper)
        low_bound_rejects = rho_batch(self.deltas, self.cache['m_fp'])
        up_bound_rejects  = psi_batch(self.deltas, self.cache['m_fp'])
    
        # lower and upper bound of correct acceptance (Eqn 7 in journal paper)
        low_bound_accepts = 1 - psi_batch(delta_As, self.cache['m_tp'])
        up_bound_accepts  = 1 - rho_batch(delta_As, self.cache['m_tp'])

        # for adjustment (2) P(A=l_j) which is dependent on delta (rejection threshold)
        # here we are measuring 1 - P(A=l_j) which is the prob of error calibrator response
        prob_response = np.array([
            (torch.sum(self.cache['tp_projs'] <= rejection_th).item() \
                + torch.sum(self.cache['fp_projs'] <= rejection_th).item()) \
                    / (self.cache['m_tp'] + self.cache['m_fp']) \
                for rejection_th in rejection_ths
        ])

        alg_cache['rejection_ths'] = rejection_ths
        alg_cache['delta_As'] = delta_As
        alg_cache['low_bound_rejects'] = low_bound_rejects
        alg_cache['up_bound_rejects'] = up_bound_rejects
        alg_cache['low_bound_accepts'] = low_bound_accepts
        alg_cache['up_bound_accepts'] = up_bound_accepts
        alg_cache['prob_response'] = prob_response

        self.cache['alg1'] = alg_cache



    def eval_alg2(self):
        """ Evaluate Algorithm 2 of "Coping with Errors" paper (Type II errors - FNs).
        """
        if self.verbose: print("Evaluating Algorithm 2...")

        alg_cache = {}

        # rejection thresholds
        rejection_ths = np.array([
            inverse_cdf(self.cache['tp_projs'], d) for d in self.deltas])

        # fraction of false positives to accept
        delta_As = np.array([
            (torch.sum(self.cache['fp_projs'] <= rejection_th) / self.cache['m_fp']).item() \
                for rejection_th in rejection_ths])

        # lower and upper bound of correct acceptance (Eqn 20 in journal paper)
        low_bound_accepts = 1 - psi_batch(self.deltas, self.cache['m_tp'])
        up_bound_accepts  = 1 - rho_batch(self.deltas, self.cache['m_tp'])

        # lower and upper bound of correct rejection (Eqn 21 in journal paper)
        low_bound_rejects = rho_batch(delta_As, self.cache['m_fp'])
        up_bound_rejects  = psi_batch(delta_As, self.cache['m_fp'])

        # for adjustment (2) P(A=l_j) which is dependent on delta (rejection threshold)
        # here we are measuring 1 - P(A=l_j) which is the prob of error calibrator response
        prob_response = np.array([
            (torch.sum(self.cache['tp_projs'] <= rejection_th).item() \
                + torch.sum(self.cache['fp_projs'] <= rejection_th).item()) \
                    / (self.cache['m_tp'] + self.cache['m_fp']) \
                for rejection_th in rejection_ths
        ])

        alg_cache['rejection_ths'] = rejection_ths
        alg_cache['delta_As'] = delta_As
        alg_cache['low_bound_rejects'] = low_bound_rejects
        alg_cache['up_bound_rejects'] = up_bound_rejects
        alg_cache['low_bound_accepts'] = low_bound_accepts
        alg_cache['up_bound_accepts'] = up_bound_accepts
        alg_cache['prob_response'] = prob_response
        
        self.cache['alg2'] = alg_cache


    def adjust_probs(self, alg='alg1'):
        """
        Adjust probabilities for the given algorithm for probabilities of 
        P(l=l_j|A=l_j) instead of P(A=l_j|l=l_j) as in the original paper.

        Note: adds `adj_{bounds}` to the cache for the given algorithm.
        """
        alg_cache = self.cache[alg]

        alg_cache['adj_low_bound_accepts'] = \
            alg_cache['low_bound_accepts'] * self.cache['prob_match'] / (1-alg_cache['prob_response'])
        alg_cache['adj_up_bound_accepts'] = \
            alg_cache['up_bound_accepts'] * self.cache['prob_match'] / (1-alg_cache['prob_response'])

        alg_cache['adj_up_bound_accepts'][alg_cache['adj_up_bound_accepts']> 1] = 1

        alg_cache['adj_low_bound_rejects'] = \
            alg_cache['low_bound_rejects'] * (1-self.cache['prob_match']) / alg_cache['prob_response']
        alg_cache['adj_up_bound_rejects'] = \
            alg_cache['up_bound_rejects'] * (1-self.cache['prob_match']) / alg_cache['prob_response']

        alg_cache['adj_up_bound_rejects'][alg_cache['adj_up_bound_rejects'] > 1] = 1

        return alg_cache
    

    def eval_both(self):
        """ Evaluate both algorithms of "Coping with Errors" paper.
        """
        self.eval_alg1()
        self.eval_alg2()

        self.adjust_probs('alg1')
        self.adjust_probs('alg2')


    def eval_empirical(
            self, 
            test_features = None, 
            test_masks = None, 
            test_scores = None,
            alg = 'alg2'
        ):

        if alg not in self.cache:
            raise ValueError(f"Algorithm {alg} has not been evaluated. Please run eval_alg1() or eval_alg2() first.")

        # if scores are not provided, calculate them as projections to the fisher direction
        if test_scores is None:
            test_scores = torch.matmul(
                test_features.float().to(self.device), self.cache['direction']
            ).cpu()

        rejection_ths = self.cache[alg]['rejection_ths']
  
        # percentage of test responses below each rejection threshold
        per_test_response = np.array([
            torch.sum(test_scores <= rejection_th).item() / len(test_scores) \
                for rejection_th in tqdm(rejection_ths)
        ])

        # percentage of test responses below each rejection threshold (that matches the token)
        adj_empirical_accepts = np.array([
            np.mean(test_masks[test_scores > rejection_th]) \
                for rejection_th in rejection_ths
        ])

        adj_empirical_rejects = np.array([
            np.mean(~test_masks[test_scores <= rejection_th]) \
                for rejection_th in rejection_ths
        ])

        self.cache[alg]['per_test_response'] = per_test_response
        self.cache[alg]['adj_empirical_accepts'] = adj_empirical_accepts
        self.cache[alg]['adj_empirical_rejects'] = adj_empirical_rejects


    def save_cache(self, cache_file=None):
        """
        Save the cache to a file.
        """
        if cache_file is None:
            cache_file = self.cache_file

        utils.savepickle(cache_file, self.cache)
        if self.verbose: print(f"Cache saved to {cache_file}")

    def load_cache(self, cache_file=None):
        """
        Load the cache from a file.
        """
        if cache_file is None:
            cache_file = self.cache_file

        self.cache = utils.loadpickle(cache_file)
        if self.verbose: print(f"Cache loaded from {cache_file}")


    def visualise_bounds(self, suffix='', output_path=None):

        fig, axs = plt.subplots(1, 2, figsize=(9.5, 3))

        if suffix == 'adj_':
            eqn_reject = r'$P(l=l^x|A=l^x)$'
            eqn_accept = r'$P(l=l_j|A=l_j)$'
        else:
            eqn_reject = r'$P(A=l^x|l=l^x)$'
            eqn_accept = r'$P(A=l_j|l=l_j)$'

        for j, alg_name in enumerate(['alg1', 'alg2']):

            if alg_name not in self.cache:
                raise ValueError(f"Algorithm {alg_name} has not been evaluated. Please run eval_alg1() or eval_alg2() first.")

            cache = self.cache[alg_name]

            axs[j].plot(cache['rejection_ths'], cache[suffix+'low_bound_rejects'], 
                label='Lower bound of rejection ' + eqn_reject, color='red')
            axs[j].plot(cache['rejection_ths'], cache[suffix+'up_bound_rejects'], 
                label='Upper bound of rejection ' + eqn_reject, color='red', linestyle='--')
            axs[j].plot(cache['rejection_ths'], cache[suffix+'low_bound_accepts'], 
                label=r'Lower bound of acceptance ' + eqn_accept, color='green')
            axs[j].plot(cache['rejection_ths'], cache[suffix+'up_bound_accepts'], 
                label=r'Upper bound of acceptance ' + eqn_accept, color='green',linestyle='--')
            axs[j].set_xlabel('Rejection Thresholds')
            axs[j].set_ylabel('Probability')

            if j == 0:
                axs[j].set_title('Algorithm 1')
            else:
                axs[j].legend(bbox_to_anchor=(1.05, 1), loc='upper left', title=r'Bounds for $F(u)=l_j$')
                axs[j].set_title('Algorithm 2')

        plt.tight_layout()
        if output_path is not None:
            plt.savefig(output_path, bbox_inches='tight')
        else:
            plt.show()



class TokenCalibratorPack:

    def __init__(
        self, 
        thresholds: dict = None,
        bounds: dict = None,
        directions: dict = None,
        calibrators_path: str = None
    ):
        self.thresholds = thresholds
        self.bounds = bounds
        self.directions = directions
        self.calibrators_path = calibrators_path

        if self.calibrators_path is not None:
            self._load_from_path()

        if self.directions is None:
            self.directions = {layer_name: {} for layer_name in self.thresholds}

    def _load_from_path(self):
        """ Load tokenwise calibrators from the specified path.
        """
        print(f'Loading token calibrators from {self.calibrators_path}')

        # find layer folders in the calibrators path
        layer_folders = os.listdir(self.calibrators_path)

        self.thresholds = {}
        self.bounds = {}
        self.directions = {}

        for layer_folder in layer_folders:

            layer_path = os.path.join(self.calibrators_path, layer_folder)
            token_files = [f for f in os.listdir(layer_path) if f.endswith('.pkl')]

            token_thresholds = {}
            token_bounds = {}
            token_directions = {}

            for file in tqdm(token_files, desc=f'Processing {layer_folder}'):

                # find token (int)
                token = int(file.split('.pkl')[0])

                # load token calibrator contents
                calibrator_contents = utils.loadpickle(os.path.join(layer_path, file))

                # load fisher direction
                if 'direction' in calibrator_contents:
                    # loading token direction
                    token_directions[token] = calibrator_contents['direction']

                # loading acceptance thresholds and bounds
                token_thresholds[token] = calibrator_contents['alg2']['rejection_ths']
                token_bounds[token] = calibrator_contents['alg2']['adj_low_bound_accepts']

            self.thresholds[layer_folder] = token_thresholds
            self.bounds[layer_folder] = token_bounds
            self.directions[layer_folder] = token_directions


    def remove_tokens(self, tokens: list):
        """ Remove tokens from the calibrator pack.
        """
        for layer in self.thresholds:
            to_remove = []
            for token in tokens:
                if token in self.thresholds[layer]:
                    to_remove.append(token)

            for token in to_remove:
                del self.thresholds[layer][token]
                del self.bounds[layer][token]
                if token in self.directions[layer]:
                    del self.directions[layer][token]

        print('Removed {} tokens'.format(len(tokens)))


    def eval_example(
            self,
            hidden_state = None,
            score: float = None,
            pred: int = None,
            layer_name: str = None,
            range_limit: bool = True,
            confidence_limit: float = None
        ):
        """
        Find confidence score for the given hidden state and prediction.
        If score is not provided, it will be calculated as a dot product of the hidden state
        and the direction for the given layer and prediction.
        """
        if pred not in self.thresholds[layer_name]:
            conf = np.nan

        else:
            if score is None:
                score = torch.matmul(
                    hidden_state.cpu(), 
                    self.directions[layer_name][pred].half()
                )

            if range_limit:
                within_range = (score > self.thresholds[layer_name][pred].min()) \
                    and (score < self.thresholds[layer_name][pred].max()) 
            
                if not within_range:
                    return np.nan 

            conf = scores_to_bound(
                self.thresholds[layer_name][pred], 
                self.bounds[layer_name][pred], 
                [score]
            )[0]

        if confidence_limit is None:
            return conf

        if (conf == np.nan) or (conf < confidence_limit):
            return False

        return True



