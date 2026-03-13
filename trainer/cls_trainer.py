import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
from models.cls.fusion import fusion
from utils.metrics import calculate_detailed_metrics
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve, auc
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from losses.cls_loss import FocalLoss
import time

class Trainer:
    def __init__(self, config, fold):
        self.config = config
        self.mode = self.config.mode
        self.fold = fold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = fusion(config).to(self.device)
        
        # self.criterion = nn.CrossEntropyLoss()
        
        self.optimizer = optim.Adam(self.model.parameters(), 
                                    lr=config.lr, 
                                    weight_decay=config.reg)
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.epochs)
        
        os.makedirs(config.output_dir, exist_ok=True)
        
        self.log_file = os.path.join(config.output_dir, 'train_log.txt')
        with open(self.log_file, 'w') as f:
            header = (f"{'Epoch':>6}, {'Train_Loss':>12}, {'Train_AUC':>10}, "
                    f"{'Val_Loss':>12}, {'Val_AUC':>10}, {'Prob_Max':>10}, "
                    f"{'Prob_Min':>10}, {'Prob_Mean':>10}, "
                    f"{'Logit_pCR':>12}, {'Logit_npCR':>12}\n")
            f.write(header)
            
        self.lowest_loss = 1e8
    def train(self, train_loader, val_loader):
        self.criterion = FocalLoss(alpha=self.calculate_weights(train_loader), gamma=1)
        # self.criterion = nn.CrossEntropyLoss()
        self.history = {'train_loss': [], 'val_loss': []}
        self.patience = self.config.patience
        best_epoch, best_val_result = None, None
    
        for epoch in range(self.config.epochs):
            train_results = self.train_one_epoch(train_loader)
            
            val_results = self.validate(val_loader, epoch)
            
            self.scheduler.step()
            self.history['train_loss'].append(train_results['loss'])
            self.history['val_loss'].append(val_results['loss'])
            
            with open(self.log_file, 'a') as f:
                row_str = (f"{epoch:>6}, {train_results['loss']:>12.4f}, {train_results['auc']:>10.4f}, "
                        f"{val_results['loss']:>12.4f}, {val_results['auc']:>10.4f}, {val_results['prob_max']:>10.4f}, "
                        f"{val_results['prob_min']:>10.4f}, {val_results['prob_mean']:>10.4f}, "
                        f"{val_results['logit_pcr_mean']:>12.4f}, {val_results['logit_npcr_mean']:>12.4f}\n")
                f.write(row_str)
                        
            if val_results['loss'] < self.lowest_loss:
                self.elast_stop_count = 0
                self.lowest_loss = val_results['loss']
                best_epoch = epoch
                best_val_result = val_results
                torch.save(self.model.state_dict(), os.path.join(self.config.output_dir, 'best_model.pth'))
            else:
                self.elast_stop_count += 1
                if self.elast_stop_count >= self.patience:
                    print(f"Early stopping triggered at epoch {epoch}. Training stopped. Best epoch: {epoch - self.elast_stop_count}")
                    break
            
        print("Training finished. Saving best results...")
        print(f"Epoch {best_epoch}: Val AUC of best model: {best_val_result['auc']:.4f} saved!")
        self.model.load_state_dict(torch.load(os.path.join(self.config.output_dir, 'best_model.pth')))
        
        best_train_res = self.validate(train_loader, epoch=-1)
        best_val_res = self.validate(val_loader, epoch=-1)
        
        self.save_phase_results('train', best_train_res['labels'], best_train_res['probs'], best_train_res['patient_info'])
        self.save_phase_results('val', best_val_res['labels'], best_val_res['probs'], best_val_res['patient_info'])
                
        self.plot_loss_curve()

    def train_one_epoch(self, loader):
        self.model.train()
        total_loss, all_probs, all_labels = 0.0, [], []
        all_patient_ids, all_pathology_ids, all_names = [], [], []
        accumulation_steps = 8
        
        data_time = 0.0
        model_time = 0.0
        end = time.time()
        
        for i, patient_data in enumerate(loader):
            data_time += time.time() - end
            
            start_model = time.time()
            instances = patient_data['instances'].to(self.device)
            clins = patient_data['clins'].to(self.device)
            us = patient_data['us'].to(self.device)
            wsi_feature = patient_data['wsi_feature'].to(self.device)
            labels = patient_data['label'].to(self.device)
            
            model_return = self.model(
                wsi_modality=instances.squeeze(0), 
                clin_modality=clins, 
                us_modality=us, 
                wsi_feature=wsi_feature,
                label=labels, 
                instance_eval=True
            )
            
            logits_fusion, aux_loss = model_return['logits'], model_return['aux_loss']

            loss_fusion = self.criterion(logits_fusion, labels)

            batch_loss = (1 - self.config.aux_weight) * loss_fusion + \
                         self.config.aux_weight * aux_loss
                         
            batch_loss = batch_loss / accumulation_steps
            batch_loss.backward()

            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(loader):
                self.optimizer.step()
                self.optimizer.zero_grad()
                            
            total_loss += batch_loss.item() * accumulation_steps
            
            probs = torch.softmax(logits_fusion, dim=1)[:, 1].detach().cpu().numpy()
            
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())
            
            patient_ids = patient_data['patient_id']
            pathology_ids = patient_data['pathology_id']
            names = patient_data['name']

            all_patient_ids.extend(patient_ids)
            all_pathology_ids.extend(pathology_ids)
            all_names.extend(names)
            
            model_time += time.time() - start_model
            end = time.time()
            
        print(f"Epoch Data Time: {data_time:.2f}s, Model Time: {model_time:.2f}s")
        epoch_auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0
        return {'loss': total_loss / len(loader), 'auc': epoch_auc, 'patient_info': (all_patient_ids, all_pathology_ids, all_names), 'probs': all_probs, 'labels': all_labels}

    def validate(self, loader, epoch):
        self.model.eval()
        all_probs = []
        all_labels = []
        total_loss, total_loss_fusion, total_loss_instance = 0.0, 0.0, 0.0
        all_patient_ids, all_pathology_ids, all_names = [], [], []
        all_logits = []
        
        with torch.no_grad():
            for patient_data in loader:
                instances = patient_data['instances'].to(self.device)
                clins = patient_data['clins'].to(self.device)
                us = patient_data['us'].to(self.device)
                wsi_feature = patient_data['wsi_feature'].to(self.device)
                labels = patient_data['label'].to(self.device)
                
                model_return = self.model(
                    wsi_modality=instances.squeeze(0), 
                    clin_modality=clins, 
                    us_modality=us, 
                    wsi_feature=wsi_feature,
                    instance_eval=True, 
                    label=labels
                )
                logits_fusion, aux_loss = model_return['logits'], model_return['aux_loss']
                
                loss_fusion = self.criterion(logits_fusion, labels)
                batch_loss = (1 - self.config.aux_weight) * loss_fusion + \
                         self.config.aux_weight * aux_loss
                
                total_loss += batch_loss.item()
                
                all_logits.extend(logits_fusion.cpu().numpy())
                probs = torch.softmax(logits_fusion, dim=1)[:, 1].cpu().numpy()
                all_probs.extend(probs)
                all_labels.extend(labels.cpu().numpy())
                
                patient_ids = patient_data['patient_id']
                pathology_ids = patient_data['pathology_id']
                names = patient_data['name']
                
                all_patient_ids.extend(patient_ids)
                all_pathology_ids.extend(pathology_ids)
                all_names.extend(names)

        all_probs = np.array(all_probs)
        all_logits = np.array(all_logits)
        
        logits_npcr = all_logits[:, 0]
        logits_pcr = all_logits[:, 1] 
        
        logit_pcr_mean = np.mean(logits_pcr)
        logit_npcr_mean = np.mean(logits_npcr)
        
        prob_max, prob_min, prob_mean = np.max(all_probs), np.min(all_probs), np.mean(all_probs)
        
        epoch_auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0

        return {
            'loss': total_loss / len(loader), 
            'auc': epoch_auc, 
            'prob_max': prob_max, 'prob_min': prob_min, 'prob_mean': prob_mean,
            'logit_pcr_mean': logit_pcr_mean,
            'logit_npcr_mean': logit_npcr_mean,
            'patient_info': (all_patient_ids, all_pathology_ids, all_names), 
            'probs': all_probs, 'labels': all_labels
        }
    
    def test(self, test_loader):
            self.model.load_state_dict(torch.load(os.path.join(self.config.output_dir, 'best_model.pth')))
            self.model.eval()
            
            all_probs, all_labels, all_preds = [], [], []
            all_patient_ids, all_pathology_ids, all_names = [], [], []
            
            with torch.no_grad():
                for patient_data in test_loader:
                    instances = patient_data['instances'].to(self.device)
                    clins = patient_data['clins'].to(self.device)
                    us = patient_data['us'].to(self.device)
                    wsi_feature = patient_data['wsi_feature'].to(self.device)
                    labels = patient_data['label'].to(self.device)
                    
                    model_return = self.model(
                        wsi_modality=instances.squeeze(0), 
                        clin_modality=clins, 
                        us_modality=us, 
                        wsi_feature=wsi_feature,
                        instance_eval=False
                    )
                    logits_fusion = model_return['logits']
                    
                    prob = torch.softmax(logits_fusion, dim=1)[:, 1]
                    pred = torch.argmax(logits_fusion, dim=1)
                    
                    all_probs.extend(prob.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_preds.extend(pred.cpu().numpy())
                    
                    patient_ids = patient_data['patient_id']
                    pathology_ids = patient_data['pathology_id']
                    names = patient_data['name']
                    
                    all_patient_ids.extend(patient_ids)
                    all_pathology_ids.extend(pathology_ids)
                    all_names.extend(names)
            
            metrics = calculate_detailed_metrics(all_labels, all_probs, all_preds)
            test_results = {'patient_info': (all_patient_ids, all_pathology_ids, all_names), 'probs': all_probs, 'labels': all_labels}
            self.save_phase_results('test', test_results['labels'], test_results['probs'], test_results['patient_info'])
            return metrics
        
        
    # utils
    def save_phase_results(self, phase, labels, probs, info):
        probs = np.array(probs)
        preds = (probs > 0.5).astype(int)
        p_ids, path_ids, names = info
        phase_dir = os.path.join(self.config.output_dir, phase)
        os.makedirs(phase_dir, exist_ok=True)

        res_df = pd.DataFrame({
            'Patient_ID': p_ids,
            'Pathology_ID': path_ids,
            'Name': names,
            'Actual_Label': labels,
            'Predicted_Prob': probs,
            'Prediction': preds
        })
        res_df.to_csv(os.path.join(phase_dir, 'results.csv'), index=False)

        # 2. 混淆矩阵：固定为 cm.png
        cm = confusion_matrix(labels, preds)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='RdPu',
                    xticklabels=['Non-pCR', 'pCR'], yticklabels=['Non-pCR', 'pCR'])
        plt.title(f'{phase.capitalize()} Confusion Matrix')
        plt.savefig(os.path.join(phase_dir, 'cm.png'))
        plt.close()

        # 3. ROC 曲线：固定为 roc.png
        if len(np.unique(labels)) > 1:
            fpr, tpr, _ = roc_curve(labels, probs)
            roc_auc = auc(fpr, tpr)
            plt.figure()
            plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
            plt.plot([0, 1], [0, 1], '--', color='grey')
            plt.title(f'{phase.capitalize()} ROC Curve')
            plt.legend(loc='lower right')
            plt.savefig(os.path.join(phase_dir, 'roc.png'))
            plt.close()
            
    def calculate_weights(self, train_loader):
        train_labels = []
        for patient_data in train_loader:
            labels = patient_data['label'].cpu().numpy()
            train_labels.extend(labels)
        train_labels = np.array(train_labels)
        num_samples = len(train_labels)
        num_class_0 = np.sum(train_labels == 0)
        num_class_1 = np.sum(train_labels == 1)

        w0 = num_samples / (2.0 * num_class_0)
        w1 = num_samples / (2.0 * num_class_1)
        return torch.tensor([w0, w1], dtype=torch.float).to(self.device)
    
    def plot_loss_curve(self):
        plt.figure(figsize=(10, 6))
        plt.plot(self.history['train_loss'], label='Train Loss', color='#1f77b4', lw=2)
        plt.plot(self.history['val_loss'], label='Val Loss', color='#ff7f0e', lw=2)
        
        plt.title('Training and Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        
        plt.savefig(os.path.join(self.config.output_dir, 'loss_curve.png'))
        plt.close()
        print(f"Loss curve saved to {self.config.output_dir}/loss_curve.png")

    def extract_features(self, train_loader, val_loader, test_loader):
        # Load the best model weights
        self.model.load_state_dict(torch.load(os.path.join(self.config.output_dir, 'best_model.pth')))
        self.model.eval()

        # Dictionary to store the hooked features
        activation = {}
        def get_activation(name):
            def hook(model, input, output):
                # output[0] corresponds to the 'M' tensor from WSI model
                wsi_encode_tensor = output[0] 
                activation[name] = wsi_encode_tensor.detach().cpu().numpy()
            return hook

        # Register the hook to the WSI model
        hook_handle = self.model.wsi_model.register_forward_hook(get_activation('wsi_encode'))
        
        extracted_results = []
        print("\nStarting to extract WSI-specific features (wsi_encode) using forward hook...")
        
        # Map dataset splits to their corresponding loaders
        loaders_dict = {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        }

        with torch.no_grad():
            for split_name, loader in loaders_dict.items():
                for patient_data in loader:
                    instances = patient_data['instances'].to(self.device)
                    clins = patient_data['clins'].to(self.device)
                    us = patient_data['us'].to(self.device)
                    labels = patient_data['label'].to(self.device)

                    # Forward pass triggers the hook
                    _ = self.model(
                        wsi_modality=instances.squeeze(0), 
                        clin_modality=clins, 
                        us_modality=us, 
                        wsi_feature=None,
                        instance_eval=False
                    )
                    
                    # Retrieve the hooked features
                    features_np = activation['wsi_encode']
                    labels_np = labels.cpu().numpy()
                    
                    patient_ids = patient_data['patient_id']
                    pathology_ids = patient_data['pathology_id']
                    names = patient_data['name']
                    
                    # Store results sample by sample
                    for i in range(len(features_np)):
                        extracted_results.append({
                            'patient_id': patient_ids[i],
                            'pathology_id': pathology_ids[i],
                            'name': names[i],
                            'feature': features_np[i],
                            'label': labels_np[i],
                            'split': split_name  # Record whether it is train, val, or test
                        })
        
        # Remove the hook to free up memory
        hook_handle.remove()
        
        feature_dict = {}
        for item in extracted_results:
            key = item['pathology_id'] 
            
            feature_dict[key] = {
                'patient_id': item['patient_id'],
                'name': item['name'],
                'feature': torch.tensor(item['feature'], dtype=torch.float32),
                'label': torch.tensor(item['label'], dtype=torch.long),
                'split': item['split']
            }
        
        # Save the dictionary
        save_file = os.path.join(self.config.output_dir, 'extracted_wsi_features.pt')
        torch.save(feature_dict, save_file)
            
        print(f"Successfully extracted WSI features for {len(extracted_results)} samples.")
        print(f"Features efficiently saved as a Dict to: {save_file}\n")