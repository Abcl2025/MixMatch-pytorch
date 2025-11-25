# test_model.py
import torch
from torchvision.models import resnet18
import torchvision.transforms as transforms
from PIL import Image

# 1. Load the model (same architecture as during training)
model = resnet18(pretrained=False)        # don't load ImageNet weights again
model.fc = torch.nn.Linear(model.fc.in_features, 7)  # 7 classes for HAM10000

# 2. Load your trained weights
checkpoint = torch.load('results_ham10000_abcl/model_best.pth.tar')  # change path if needed
model.load_state_dict(checkpoint['ema_state_dict'])  # use EMA model (best performance)
# OR: model.load_state_dict(checkpoint['state_dict'])  # if you want the student model

model.eval()
if torch.cuda.is_available():
    model = model.cuda()

print(f"Model loaded! Best accuracy was: {checkpoint['best_acc']:.2f}%")

# 3. Test on one image (optional) D:\SSL Research\MixMatch-pytorch\data\ham10000\images\ISIC_0024306.jpg
img = Image.open("./data/ham10000/images/ISIC_0024306.jpg").convert('RGB')
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
input_tensor = transform(img).unsqueeze(0)
if torch.cuda.is_available():
    input_tensor = input_tensor.cuda()

with torch.no_grad():
    output = model(input_tensor)
    prob = torch.softmax(output, dim=1)
    pred = torch.argmax(prob, dim=1)

classes = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
print(f"Predicted: {classes[pred.item()]} (confidence: {prob[0][pred].item():.1%})")