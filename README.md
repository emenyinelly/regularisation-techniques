# regularisation-techniques

Data augmentation helps the model see different versions of the same image, which increases robustness.

Dropout helps prevent the network from memorizing the training set too closely.

If training accuracy is much higher than validation accuracy, the model may still be overfitting.

If both are low, the model may be underfitting.

The datset is CIFAR-10, (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
