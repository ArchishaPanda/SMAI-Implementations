import numpy as np
class Metrics:
    def __init__(self, y_true, y_pred):
        self.y_true = y_true
        self.y_pred = y_pred
        self.classes = np.unique(y_true)

    def accuracy(self):
        correct = np.sum(self.y_true == self.y_pred)
        return correct / len(self.y_true)

    def precision_macro(self):
        precisions = []
        for c in self.classes:
            tp = np.sum((self.y_true == c) & (self.y_pred == c))
            fp = np.sum((self.y_true != c) & (self.y_pred == c))
            if tp + fp == 0:
                precisions.append(0)
            else:
                precisions.append(tp / (tp + fp))
        return np.mean(precisions)
    
    def precision_micro(self):
        false_positives = 0
        true_positives = 0

        for c in self.classes:
            true_positives += np.sum((self.y_true == c) & (self.y_pred == c))
            false_positives += np.sum((self.y_true != c) & (self.y_pred == c))

        if true_positives + false_positives == 0: 
            p_micro = 0
        else:       
            p_micro = true_positives / (true_positives+false_positives)
        return p_micro

    def recall_macro(self):
        recalls = []
        for c in self.classes:
            tp = np.sum((self.y_true == c) & (self.y_pred == c))
            fn = np.sum((self.y_true == c) & (self.y_pred != c))
            if tp + fn == 0:
                recalls.append(0)
            else:
                recalls.append(tp / (tp + fn))
        return np.mean(recalls)
    
    def recall_micro(self):
        true_positives = 0
        false_negetives = 0
        for c in self.classes:
            true_positives += np.sum((self.y_true == c) & (self.y_pred == c))
            false_negetives += np.sum((self.y_true == c) & (self.y_pred != c))
        
        if true_positives + false_negetives == 0:
            r_micro = 0
        else:
            r_micro = true_positives / (true_positives+false_negetives)
        return r_micro

    def f1_score_macro(self, average='macro'):
        precisions = []
        recalls = []
        f1_scores = []

        for c in self.classes:
            tp = np.sum((self.y_true == c) & (self.y_pred == c))
            fp = np.sum((self.y_true != c) & (self.y_pred == c))
            fn = np.sum((self.y_true == c) & (self.y_pred != c))

            precision = tp / (tp + fp) if tp + fp != 0 else 0
            recall = tp / (tp + fn) if tp + fn != 0 else 0

            precisions.append(precision)
            recalls.append(recall)

            if precision + recall == 0:
                f1_scores.append(0)
            else:
                f1_scores.append(2 * precision * recall / (precision + recall))

        return np.mean(f1_scores)
       

    def f1_score_micro(self):
        p_micro = self.precision_micro()
        r_micro = self.recall_micro()
        return 2 * p_micro * r_micro / (p_micro + r_micro)

    def get_all_metrics(self):
        return {
            'accuracy': self.accuracy(),
            'precision(macro)': self.precision_macro(),
            'precision(micro)': self.precision_micro(),
            'recall(macro)': self.recall_macro(),
            'recall(micro)': self.recall_micro(),
            'f1_macro': self.f1_score_macro(),
            'f1_micro': self.f1_score_micro()
        }
