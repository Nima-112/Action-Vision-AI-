"""
model_utils.py — Utilitaires pour charger le modèle et faire des prédictions.
Projet: Détection d'Actions Humaines (Stanford40)
Architectures supportées: ResNet50, ViT-B/16
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import pandas as pd

# ══════════════════════════════════════════════════════════════
# CLASSES — Les 40 actions du dataset Stanford40
# ══════════════════════════════════════════════════════════════
CLASSES = [
    "applauding", "blowing_bubbles", "brushing_teeth", "cleaning_the_floor",
    "climbing", "cooking", "cutting_trees", "drinking", "feeding_a_horse",
    "fishing", "fixing_a_bike", "fixing_a_car", "gardening", "holding_an_umbrella",
    "jumping", "looking_through_a_microscope", "looking_through_a_telescope",
    "phoning", "playing_guitar", "playing_violin", "pouring_liquid",
    "pushing_a_cart", "reading", "riding_a_bike", "riding_a_horse",
    "rowing_a_boat", "running", "shooting_an_arrow", "smoking",
    "taking_photos", "texting_message", "throwing_frisby", "using_a_computer",
    "walking_the_dog", "washing_dishes", "watching_TV", "waving_hands",
    "writing_on_a_board", "writing_on_a_book"
]

# On essaie aussi un set réduit basé sur les fichiers du notebook
CLASSES_FROM_NOTEBOOK = sorted(list(set([
    "applauding", "blowing", "brushing", "cleaning", "climbing",
    "cooking", "drinking", "holding", "jumping", "looking",
    "phoning", "playing", "pouring", "pushing", "reading",
    "rowing", "running", "smoking", "taking", "texting",
    "using", "walking", "washing", "waving", "writing"
])))

NUM_CLASSES = len(CLASSES_FROM_NOTEBOOK)

# Labels humains plus lisibles
CLASS_LABELS = {
    "applauding": "👏 Applaudir",
    "blowing": "🫧 Souffler des bulles",
    "brushing": "🪥 Brosser les dents",
    "cleaning": "🧹 Nettoyer le sol",
    "climbing": "🧗 Escalader",
    "cooking": "🍳 Cuisiner",
    "drinking": "🥤 Boire",
    "holding": "☂️ Tenir un parapluie",
    "jumping": "🤸 Sauter",
    "looking": "🔬 Regarder (microscope/télescope)",
    "phoning": "📱 Téléphoner",
    "playing": "🎸 Jouer (guitare/violon)",
    "pouring": "🫗 Verser un liquide",
    "pushing": "🛒 Pousser un chariot",
    "reading": "📖 Lire",
    "rowing": "🚣 Ramer",
    "running": "🏃 Courir",
    "smoking": "🚬 Fumer",
    "taking": "📸 Prendre des photos",
    "texting": "💬 Envoyer un message",
    "using": "💻 Utiliser un ordinateur",
    "walking": "🐕 Promener le chien",
    "washing": "🍽️ Laver la vaisselle",
    "waving": "👋 Faire signe",
    "writing": "✍️ Écrire",
}

# ══════════════════════════════════════════════════════════════
# DATASET PERSONNALISÉ
# ══════════════════════════════════════════════════════════════
def get_class_name(filename):
    return filename.split('_')[0].split('.')[0]

class CustomImageDataset(torch.utils.data.Dataset):
    def __init__(self, files, img_dir, class_to_idx, transform=None):
        self.files = files
        self.img_dir = img_dir
        self.transform = transform
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]
        # On essaie de mapper le nom de fichier au nom de classe connu
        raw_name = get_class_name(file)
        if raw_name in self.class_to_idx:
            label = self.class_to_idx[raw_name]
        else:
            # Fallback (pour éviter plantage si fichier mal nommé)
            label = 0

        img_path = os.path.join(self.img_dir, file)
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

# ══════════════════════════════════════════════════════════════
# TRANSFORMS — Identiques au notebook
# ══════════════════════════════════════════════════════════════
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


# ══════════════════════════════════════════════════════════════
# MODÈLES
# ══════════════════════════════════════════════════════════════
def build_resnet(num_classes, pretrained=True):
    """Construit un ResNet50 avec fine-tuning sur layer4 (identique au notebook)."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_vit(num_classes, pretrained=True):
    """Construit un ViT-B/16 avec fine-tuning sur heads (identique au notebook)."""
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
    for param in model.parameters():
        param.requires_grad = False
    for param in model.heads.parameters():
        param.requires_grad = True
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


def load_model(model_path, model_type="resnet", num_classes=None):
    """Charge un modèle sauvegardé."""
    if num_classes is None:
        num_classes = NUM_CLASSES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_type == "resnet":
        model = build_resnet(num_classes, pretrained=False)
    elif model_type == "vit":
        model = build_vit(num_classes, pretrained=False)
    else:
        raise ValueError(f"Type de modèle inconnu: {model_type}")

    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device


def load_pretrained_model(model_type="resnet", num_classes=None):
    """Charge un modèle pré-entraîné ImageNet (pour démo sans fichier .pth)."""
    if num_classes is None:
        num_classes = NUM_CLASSES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_type == "resnet":
        model = build_resnet(num_classes, pretrained=True)
    else:
        model = build_vit(num_classes, pretrained=True)

    model.to(device)
    model.eval()
    return model, device


# ══════════════════════════════════════════════════════════════
# PRÉDICTION & ÉVALUATION
# ══════════════════════════════════════════════════════════════
def predict_image(model, image: Image.Image, device, classes=None, top_k=5):
    """
    Prédit la classe d'une image.
    Retourne: (top_classes, top_probabilities, all_probabilities)
    """
    if classes is None:
        classes = CLASSES_FROM_NOTEBOOK

    img_tensor = test_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

    top_probs, top_indices = torch.topk(probabilities, min(top_k, len(classes)))

    top_classes = [classes[idx.item()] for idx in top_indices]
    top_probabilities = [prob.item() * 100 for prob in top_probs]
    all_probabilities = {classes[i]: probabilities[i].item() * 100 for i in range(len(classes))}

    return top_classes, top_probabilities, all_probabilities


def evaluate_model(model, loader, device, classes):
    """Evalue le modèle sur un DataLoader."""
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='weighted'),
        "recall": recall_score(y_true, y_pred, average='weighted'),
        "f1": f1_score(y_true, y_pred, average='weighted'),
        "cm": confusion_matrix(y_true, y_pred)
    }
    return metrics, y_true, y_pred


# ══════════════════════════════════════════════════════════════
# GRAD-CAM
# ══════════════════════════════════════════════════════════════
class GradCAM:
    """Génère une heatmap Grad-CAM pour visualiser les zones importantes."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_image, class_idx=None):
        self.model.eval()
        output = self.model(input_image)

        if class_idx is None:
            class_idx = torch.argmax(output)

        self.model.zero_grad()
        output[0, class_idx].backward()

        gradients = self.gradients[0].cpu().detach().numpy()
        activations = self.activations[0].cpu().detach().numpy()

        weights = np.mean(gradients, axis=(1, 2))

        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)

        return cam


def generate_gradcam_overlay(model, image: Image.Image, device, class_idx=None):
    """Génère une image avec la superposition Grad-CAM."""
    try:
        # Vérifier que c'est un ResNet (Grad-CAM marche mieux avec CNN)
        if not hasattr(model, 'layer4'):
            return None, "Grad-CAM n'est disponible que pour ResNet."

        img_tensor = test_transform(image).unsqueeze(0).to(device)
        img_tensor.requires_grad_(True)

        gradcam = GradCAM(model, model.layer4[-1])
        cam = gradcam.generate(img_tensor, class_idx)

        # Convertir image pour affichage
        img_display = img_tensor[0].cpu().detach()
        img_display = img_display * IMAGENET_STD + IMAGENET_MEAN
        img_display = torch.clamp(img_display, 0, 1)
        img_np = img_display.permute(1, 2, 0).numpy()

        # Heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        heatmap = np.float32(heatmap) / 255

        # Superposition
        superimposed = 0.5 * heatmap + 0.5 * np.float32(img_np)
        superimposed = superimposed / np.max(superimposed)
        superimposed = np.uint8(255 * superimposed)

        return Image.fromarray(superimposed), None

    except Exception as e:
        return None, str(e)


def denormalize_image(tensor_img):
    """Dénormalise un tenseur d'image pour l'affichage."""
    img = tensor_img.cpu().clone()
    img = img * IMAGENET_STD + IMAGENET_MEAN
    img = torch.clamp(img, 0, 1)
    img = img.permute(1, 2, 0).numpy()
    return np.uint8(255 * img)
