import torch
import torch.nn as nn

class FDIModel(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super(FDIModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # batch_first=True means input should be (batch_size, sequence_length, input_size)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # x shape: (batch_size, seq_length, input_size)
        out, (hn, cn) = self.lstm(x)
        
        # out shape: (batch_size, seq_length, hidden_size)
        # We only need the output of the last time step for classification
        last_step_out = out[:, -1, :]
        
        # Pass through the fully connected layers
        res = self.fc(last_step_out)
        
        return res
