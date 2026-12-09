"""Ordinal screening evaluation and validation-only temperature scaling."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             log_loss, precision_score, recall_score, f1_score,
                             roc_auc_score)

CLASSES = np.arange(5)
REFERABLE = 2


def reliability(probabilities, labels, bins=10):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    result = []
    for i in range(bins):
        mask = (confidence >= i/bins) & ((confidence < (i+1)/bins) if i < bins-1 else True)
        if mask.any():
            result.append(dict(bin=i, probability=float(confidence[mask].mean()),
                               accuracy=float(correct[mask].mean()), count=int(mask.sum())))
    return result


def summarize(labels, probabilities):
    labels = np.asarray(labels)
    pred = probabilities.argmax(axis=1)
    matrix = confusion_matrix(labels, pred, labels=CLASSES)
    positive = labels >= REFERABLE
    referral = pred >= REFERABLE
    curve = reliability(probabilities, labels)
    kappa = float(cohen_kappa_score(labels, pred, labels=CLASSES, weights="quadratic"))
    recall = recall_score(labels, pred, labels=CLASSES, average=None, zero_division=0)
    precision = precision_score(labels, pred, labels=CLASSES, average=None, zero_division=0)
    severe = labels >= 3
    if len(np.unique(labels)) == len(CLASSES):
        macro_ovr_auc = float(roc_auc_score(labels, probabilities, labels=CLASSES, multi_class="ovr", average="macro"))
    else:
        macro_ovr_auc = None
    return dict(count=len(labels), support=matrix.sum(axis=1).tolist(), confusion=matrix.tolist(),
                qwk=kappa if np.isfinite(kappa) else None,
                recall=recall.tolist(), macro_recall=float(recall.mean()),
                balanced_accuracy=float(recall[matrix.sum(axis=1) > 0].mean()),
                precision=precision.tolist(), macro_precision=float(precision.mean()),
                false_negatives=int((positive & ~referral).sum()), false_positives=int((~positive & referral).sum()),
                severe_support=int(severe.sum()), severe_underestimated=int((severe & (pred < labels)).sum()),
                severe_recall=float((pred[severe] >= 3).mean()) if severe.any() else None,
                severe_underestimation_rate=float((pred[severe] < labels[severe]).mean()) if severe.any() else None,
                mean_absolute_grade_error=float(np.abs(pred-labels).mean()),
                accuracy=float(accuracy_score(labels, pred)),
                f1=f1_score(labels, pred, labels=CLASSES, average=None, zero_division=0).tolist(),
                macro_f1=float(f1_score(labels, pred, labels=CLASSES, average="macro", zero_division=0)),
                weighted_f1=float(f1_score(labels, pred, labels=CLASSES, average="weighted", zero_division=0)),
                referable_recall=float(referral[positive].mean()) if positive.any() else None,
                specificity=float((~referral[~positive]).mean()) if (~positive).any() else None,
                referable_count=int(positive.sum()), nonreferable_count=int((~positive).sum()),
                referable_auc=float(roc_auc_score(positive, probabilities[:, REFERABLE:].sum(axis=1)))
                if positive.any() and (~positive).any() else None,
                macro_ovr_auc=macro_ovr_auc,
                reliability=curve, brier=float(np.square(probabilities - np.eye(5)[labels]).sum(axis=1).mean()),
                ece=sum(abs(b["probability"]-b["accuracy"])*b["count"] for b in curve)/len(labels),
                nll=float(log_loss(labels, probabilities, labels=CLASSES)),
                confidence_histogram=np.histogram(probabilities.max(axis=1), bins=np.linspace(0, 1, 11))[0].tolist())


def temperature(logits, labels):
    fit = minimize_scalar(lambda log_t: log_loss(labels, softmax(logits / np.exp(log_t), axis=1),
                                                  labels=CLASSES), bounds=(-3, 3), method="bounded")
    return float(np.exp(fit.x))


def threshold(probabilities, labels, minimum_coverage=.75):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    choices = []
    for candidate in np.linspace(.20, .95, 31):
        accepted = confidence >= candidate
        if accepted.mean() >= minimum_coverage:
            choices.append((float(correct[accepted].mean()), float(accepted.mean()), float(candidate)))
    return max(choices)[2] if choices else .20


def bootstrap_qwk(labels, probabilities, groups, seed=41, draws=300):
    rng = np.random.default_rng(seed)
    buckets = [np.flatnonzero(groups == value) for value in np.unique(groups)]
    pred = probabilities.argmax(axis=1)
    scores = []
    for _ in range(draws):
        sample = np.concatenate([buckets[i] for i in rng.integers(len(buckets), size=len(buckets))])
        if np.unique(np.concatenate((labels[sample], pred[sample]))).size > 1:
            scores.append(cohen_kappa_score(labels[sample], pred[sample], labels=CLASSES, weights="quadratic"))
    return np.quantile(scores, [.025, .975]).tolist() if scores else None


# Conservative quality thresholds inherited from the image ingestion protocol.
QUALITY_RULE = {"brightness_min": 35, "contrast_min": 12, "blur_min": 15,
                "dark_fraction_max": .70, "clipped_fraction_max": .08}


def quality_flags(rows, rule):
    flags = np.zeros(len(rows), dtype=bool)
    for key, limit in rule.items():
        feature, direction = key.rsplit("_", 1)
        if feature in rows:
            values = np.asarray(rows[feature])
            flags |= values < limit if direction == "min" else values > limit
    return flags


def operating_metrics(labels, probabilities, quality_review, cutoff, referable_grade=REFERABLE):
    labels = np.asarray(labels)
    grade = probabilities.argmax(axis=1)
    diseased = labels >= referable_grade
    referred = grade >= referable_grade
    confidence_review = probabilities.max(axis=1) < cutoff
    review = quality_review | confidence_review
    accepted = ~review
    accepted_diseased = accepted & diseased
    return dict(count=len(labels), accepted=int(accepted.sum()), abstained=int(review.sum()),
                coverage=float(accepted.mean()), abstention_rate=float(review.mean()),
                quality_review_count=int(quality_review.sum()), confidence_review_count=int(confidence_review.sum()),
                accepted_error_count=int((accepted & (grade != labels)).sum()),
                accepted_error_rate=float((grade[accepted] != labels[accepted]).mean()) if accepted.any() else None,
                diseased=int(diseased.sum()), accepted_diseased=int(accepted_diseased.sum()),
                accepted_diseased_referred=int((accepted_diseased & referred).sum()),
                accepted_referable_recall=float(referred[accepted_diseased].mean()) if accepted_diseased.any() else None,
                diseased_reviewed=int((diseased & review).sum()),
                diseased_review_proportion=float(review[diseased].mean()) if diseased.any() else None,
                diseased_referred_or_reviewed=int((diseased & (referred | review)).sum()),
                accepted_false_negatives=int((accepted_diseased & ~referred).sum()))


def validation_cutoff(labels, probabilities, quality_review, target):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    options = []
    for cutoff in np.linspace(.20, .95, 31):
        accepted = (~quality_review) & (confidence >= cutoff)
        if accepted.any() and accepted.mean() >= target:
            options.append((float(correct[accepted].mean()), float(accepted.mean()), float(cutoff)))
    # Preserve mandatory quality review when it alone makes the target infeasible.
    return max(options)[2] if options else .20


def choose_review_policy(rows, labels, probabilities, target):
    """Select a stricter blur gate only if validation supports the same coverage target."""
    options = []
    for blur_min in (15, 20, 25):
        rule = dict(QUALITY_RULE, blur_min=blur_min)
        flags = quality_flags(rows, rule)
        cutoff = validation_cutoff(labels, probabilities, flags, target)
        rates = operating_metrics(labels, probabilities, flags, cutoff)
        if rates["coverage"] >= target:
            options.append((rates, -blur_min, rule, flags, cutoff))
        if blur_min == 15:
            fallback = (rule, flags, cutoff)
    if not options:
        return fallback
    best = max(options, key=lambda item: (-item[0]["accepted_error_rate"], item[0]["coverage"], item[1]))
    return best[2:]
