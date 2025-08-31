# Animal Image Classification with Transfer Learning

🏆 **94.26% Validation Accuracy** achieved using ResNet50 transfer learning on 15 animal species

## 🎯 Project Overview

This project implements a deep learning model for classifying 15 different animal species using transfer learning with ResNet50. The model achieves research-level performance with 94.26% validation accuracy.

### 📊 Results
- **Validation Accuracy**: 94.26%
- **Training Accuracy**: 94.11%
- **Model**: ResNet50 + Transfer Learning
- **Classes**: 15 animal species
- **Dataset Size**: 1,944 images

## 🚀 Quick Start

### Installation
git clone https://github.com/your-username/animal-classification.git
cd animal-classification
pip install -r requirements.txt


## 🔧 Technical Details

### Model Architecture
- **Base Model**: ResNet50 (pre-trained on ImageNet)
- **Trainable Parameters**: 1,219,343
- **Total Parameters**: 24,811,151
- **Transfer Learning**: Frozen ResNet50 + Custom classifier head

### Training Configuration
- **Optimizer**: Adam (lr=0.001 → 0.0001)
- **Batch Size**: 32
- **Epochs**: 9 (early stopping)
- **Data Augmentation**: Rotation, shifts, zoom, brightness variation

## 📈 Performance

### Training Progress
- **Epoch 1**: 47% → **Epoch 2**: 79% → **Final**: 94.26%
- **Perfect convergence**: Both training and validation loss decreased smoothly
- **No overfitting**: Validation accuracy slightly higher than training

### Animal Classes
Bear, Bird, Cat, Cow, Deer, Dog, Dolphin, Elephant, Giraffe, Horse, Kangaroo, Lion, Panda, Tiger, Zebra

## 🛠 Technologies Used
- **Python 3.8+**
- **TensorFlow 2.x**
- **Keras**
- **ResNet50**
- **OpenCV**
- **Matplotlib**
- **Scikit-learn**


## 🎯 Key Features
- ✅ Transfer learning implementation
- ✅ Data augmentation pipeline
- ✅ Early stopping and learning rate scheduling
- ✅ Comprehensive evaluation metrics
- ✅ Visualization tools
- ✅ Modular, reusable code structure

## 📊 Results Visualization

![Training History](results/training_history.png)
![Confusion Matrix](results/confusion_matrix.png)

## 🚀 Future Improvements
- [ ] Deploy as web application
- [ ] Add mobile app interface
- [ ] Implement model quantization for edge deployment
- [ ] Extend to more animal species
- [ ] Add real-time video classification

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments
- Transfer learning approach inspired by ResNet50 research
- Dataset preprocessing techniques from computer vision best practices
- Special thanks to the deep learning community for resources and guidance

