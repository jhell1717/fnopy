import torch
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
import mlflow
import mlflow.pytorch  # Optional, for model logging


class Trainer:
    def __init__(self, model, train_loader, val_loader, patience=None, lr=1e-3):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = torch.nn.MSELoss()

        self.train_losses = []
        self.val_losses = []

        self.early_stopping = False
        self.patience = patience
        self.min_delta = 1e-4
        self.best_val_loss = np.inf
        self.counter = 0

        # Store training parameters for MLflow
        self.params = {
            "learning_rate": lr,
            "patience": patience
        }

    def _train(self):
        self.model.train()
        epoch_loss = 0.0
        for input, output, geom, mass_flows in self.train_loader:
            input = input.to('cuda')
            output = output.to('cuda')
            geom = geom.to('cuda')
            mass_flows = mass_flows.to('cuda')

            self.optimiser.zero_grad()
            pred = self.model(input, geom, mass_flows)
            loss = self.loss_fn(pred, output)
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
            for input, output, geom, mass_flows in self.val_loader:
                input = input.to('cuda')
                output = output.to('cuda')
                geom = geom.to('cuda')
                mass_flows = mass_flows.to('cuda')

                pred_val = self.model(input, geom, mass_flows)
                loss_val = self.loss_fn(pred_val, output)
                val_loss += loss_val.item() * input.size(0)

        avg_val_loss = val_loss / len(self.val_loader.dataset)
        self.val_losses.append(avg_val_loss)
        return avg_val_loss

    def train_model(self, epochs=1000, experiment_name="default", run_name="run"):
        import mlflow
        import mlflow.pytorch

        # Set experiment
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=run_name):
            # Log training hyperparameters
            mlflow.log_params(self.params)

            # Log model config if available
            if hasattr(self.model, "model_config"):
                flat_model_config = {
                    k: (str(v) if not isinstance(v, (int, float, str, bool)) else v)
                    for k, v in self.model.model_config.items()
                }
                mlflow.log_params(flat_model_config)

            # Optional: Log full model architecture
            with open("model_architecture.txt", "w") as f:
                f.write(str(self.model))
            mlflow.log_artifact("model_architecture.txt")

            for epoch in range(epochs):
                if self.early_stopping:
                    print(f"Early stopping triggered at epoch: {epoch}")
                    break

                avg_train_loss = self._train()
                avg_val_loss = self._val()

                print(f"Epoch {epoch + 1}/{epochs}, "
                    f"Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")

                # Log metrics to MLflow
                mlflow.log_metric("train_loss", avg_train_loss, step=epoch)
                mlflow.log_metric("val_loss", avg_val_loss, step=epoch)

                # Early stopping logic
                if self.patience is not None:
                    if self.best_val_loss - avg_val_loss > self.min_delta:
                        self.best_val_loss = avg_val_loss
                        self.counter = 0
                    else:
                        self.counter += 1
                        if self.counter >= self.patience:
                            self.early_stopping = True

            # Log trained model
            mlflow.pytorch.log_model(self.model, "model")

            # Log loss plot
            self.plot_loss(save_path="loss_plot.png")
            mlflow.log_artifact("loss_plot.png")


    def plot_loss(self, save_path=None):
        plt.figure()
        plt.plot(self.train_losses, label='train')
        plt.plot(self.val_losses, label='val')
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title("Training Loss Over Epochs")
        plt.grid(True)
        plt.legend()
        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
