#testing
from net.src.attention import attention
import torch

Q = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0]
])

K = torch.tensor([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0]
])

V = torch.tensor([
    [1.0, 2.0],
    [3.0, 1.0],
    [0.0, 4.0]
])

output = attention(Q, K, V)
print(output)
reference = torch.nn.functional.scaled_dot_product_attention(
    Q.unsqueeze(0),
    K.unsqueeze(0),
    V.unsqueeze(0)
)

print("Our output:")
print(output)

print("PyTorch output:")
print(reference.squeeze(0))

print("Maximum difference:")
print(torch.max(torch.abs(output - reference.squeeze(0))))