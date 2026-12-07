# Using the prototype

## Explore a sample

Under **Explore a sample leaf**, choose a condition and select **Explore this sample**. The result page shows general follow-up steps and an extension resource. Samples use fixed example results and remain labelled as demonstrations.

Choose **Save summary** to keep the text on this device, then open **Saved checks** to revisit it. The summary does not store the photo or location. **Download notes** saves a text copy.

## Add a photo

Use **Choose a photo**, drag a supported image into the upload area, or use **Take a photo** on a device that supports it. Confirm that the image shows a maize leaf.

Without a connected model, **Check photo readiness** checks basic image properties. It does not classify the leaf. Once trained weights are connected, the app requests consent before sending the photo to the prediction service.

## Try an uncertain result

Select **Try an uncertain result** below the sample leaves. This example shows the follow-up guidance used when the system cannot separate the supported conditions reliably. It returns no disease label.

## Connect a trained model

Open **The project → Developer setup** and enter the prediction service address. See the [implementation notes](IMPLEMENTATION.md) for the model files and API setup.
