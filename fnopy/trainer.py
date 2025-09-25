import torch
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass



class Trainer:
    def __init__(self,model,train_loader,val_loader,patience = None,lr=1e-3):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.optimiser = torch.optim.Adam(self.model.parameters(),lr=lr)
        self.loss_fn = torch.nn.MSELoss()

        self.train_losses = []
        self.val_losses = []

        self.early_stopping = False
        if patience is not None:
            self.patience = patience
        else:
            self.patience = None
        self.min_delta = 1e-4
        self.best_val_loss = np.inf
        self.counter = 0 

    def _train(self):
        self.model.train()
        epoch_loss = 0.0
        for input,output,geom,mass_flows in self.train_loader:
            input = input.to('cuda')
            output = output.to('cuda')
            geom = geom.to('cuda')
            mass_flows = mass_flows.to('cuda')

            self.optimiser.zero_grad()
            pred = self.model(input,geom,mass_flows)
            loss = self.loss_fn(pred,output)
            loss.backward()
            self.optimiser.step()
            epoch_loss += loss.item() * input.size(0)
        
        avg_train_loss = epoch_loss / len(self.train_loader.dataset)
        self.train_losses.append(avg_train_loss)
        return avg_train_loss

    def _val(self):
        self.model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for input, output, geom, mass_flows, in self.val_loader:
                input = input.to('cuda')
                output = output.to('cuda')
                geom = geom.to('cuda')
                mass_flows = mass_flows.to('cuda')

                pred_val = self.model(input, geom, mass_flows)
                loss_val = self.loss_fn(pred_val,output)
                val_loss += loss_val.item() * input.size(0)
        
        avg_val_loss = val_loss / len(self.val_loader.dataset)
        self.val_losses.append(avg_val_loss)
        return avg_val_loss

    def train_model(self,epochs=1000):
        for epoch in range(epochs):
            if self.early_stopping:
                print(f'Early stopping triggered at epoch: {epoch}')
                break

            avg_train_loss = self._train()

            avg_val_loss = self._val()

            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

            if self.patience is not None:
                # === Early Stopping Logic ===
                if self.best_val_loss - avg_val_loss > self.min_delta:
                    self.best_val_loss = avg_val_loss
                    self.counter = 0
                else:
                    self.counter += 1
                    if self.counter >= self.patience:
                        self.early_stopping = True

    def plot_loss(self):
        plt.plot(self.train_losses,label='train')
        plt.plot(self.val_losses,label='test')
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title("Training Loss Over Epochs")
        plt.grid(True)
        plt.legend()
        plt.show()



    