import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
from skimage.metrics import structural_similarity as ssim
import torch

class Evaluator:
    def __init__(self,model,data_loader):
        self.model = model
        self.data_loader = data_loader

    def make_single_prediction(self,idx,channel=1):
        self.model.eval()

        input, output, geom, mass_flows = self.data_loader.dataset[:]

        if idx > len(input):
            raise ValueError('idx is larger than size of dataset')

        geom = geom.to('cuda')
        mass_flows = mass_flows.to('cuda')
        input = input.to('cuda')

        with torch.no_grad():
            pred = self.model(input,geom,mass_flows)

        input_np = input.cpu().numpy()
        output_np = output.cpu().numpy()
        pred_np = pred.cpu().numpy()

        input_field = input_np[idx,channel]
        pred_field = pred_np[idx,channel]
        gt_field = output_np[idx,channel]

        delta_field = np.abs(pred_field-gt_field)

        fields = {'input':input_field,'pred':pred_field,'gt':gt_field,'delta':delta_field}

        mse_val = ((pred_field-gt_field)**2).mean()
        r2_val = r2_score(gt_field.flatten(),pred_field.flatten())
        ssim_val = ssim(gt_field,pred_field,data_range=gt_field.max()-gt_field.min())

        performance = {'mse':mse_val,'r2':r2_val,'ssim':ssim_val}
        
        print(f"MSE: {mse_val:.6f}")
        print(f"R2 score: {r2_val:.6f}")
        print(f"SSIM: {ssim_val:.6f}")

                # Color scales
        vmin = np.min([input_field.min(), pred_field.min(), gt_field.min()])
        vmax = np.max([input_field.max(), pred_field.max(), gt_field.max()])
        delta_vmax = delta_field.max()

        limits = {'vmin':vmin,'vmax':vmax,'delta':delta_vmax}

        self._plot_single(fields,performance,limits)


    def _plot_single(self,fields,performance,limits):
        fig,axs = plt.subplots(1,4,figsize=(16,4))

        im0 = axs[0].imshow(fields['input'], cmap='jet', vmin=limits['vmin'], vmax=limits['vmax'])
        axs[0].set_title("Inlet - Velocity_x")

        im1 = axs[1].imshow(fields['pred'], cmap='jet', vmin=limits['vmin'], vmax=limits['vmax'])
        axs[1].set_title(f"Predicted Exit - Velocity_x - SSIM = {performance['ssim']:.3f}")

        im2 = axs[2].imshow(fields['gt'], cmap='jet', vmin=limits['vmin'], vmax=limits['vmax'])
        axs[2].set_title("Ground Truth Exit - Velocity_x")

        im3 = axs[3].imshow(fields['delta'], cmap='jet', vmin=0, vmax=limits['delta'])
        axs[3].set_title("Absolute Error (Delta)")

        for ax in axs:
            ax.axis('off')

        fig.colorbar(im2, ax=axs[:3], orientation='vertical', fraction=0.05, pad=0.02)
        fig.colorbar(im3, ax=axs[3], orientation='vertical', fraction=0.05, pad=0.02)

        plt.tight_layout()
        plt.show()

