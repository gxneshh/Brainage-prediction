import torch
import torch.nn as nn

class BrainAge3DCNN(nn.Module):
    """
    A lightweight 3D Convolutional Neural Network (3D CNN) for Brain Age regression.
    Accepts input of shape (Batch, 1, Depth, Height, Width), typically (B, 1, 64, 64, 64).
    Outputs a single continuous value representing predicted brain age.
    """
    def __init__(self):
        super(BrainAge3DCNN, self).__init__()
        
        # Block 1: Input (B, 1, 64, 64, 64) -> (B, 16, 32, 32, 32)
        self.features1 = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        
        # Block 2: (B, 16, 32, 32, 32) -> (B, 32, 16, 16, 16)
        self.features2 = nn.Sequential(
            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        
        # Block 3: (B, 32, 16, 16, 16) -> (B, 64, 8, 8, 8)
        self.features3 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        
        # Block 4: (B, 64, 8, 8, 8) -> (B, 128, 4, 4, 4)
        self.features4 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
        
        # Global Average Pooling: (B, 128, 4, 4, 4) -> (B, 128, 1, 1, 1) -> (B, 128)
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        
        # Regressor
        self.regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(64, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features1(x)
        x = self.features2(x)
        x = self.features3(x)
        x = self.features4(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.regressor(x)
        # Squeeze to shape (Batch,) or output scalar
        return x.squeeze(-1)

if __name__ == "__main__":
    # Test model forward pass
    model = BrainAge3DCNN()
    test_input = torch.randn(2, 1, 64, 64, 64)
    output = model(test_input)
    print("Model output shape:", output.shape)
    # Print total number of parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total trainable parameters:", total_params)
