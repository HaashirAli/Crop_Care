import torch

from utils.transforms import eval_transform


def format_class_name(class_name):

    return (
        class_name
        .replace("Tomato___", "")
        .replace("_", " ")
        .title()
    )


def predict_image(model, image, class_to_idx, device):

    model.eval()

    # Ensure image has three RGB channels
    image = image.convert("RGB")

    # Apply preprocessing and add batch dimension
    input_tensor = eval_transform(image)

    input_tensor = input_tensor.unsqueeze(0).to(device)

    # Generate predictions
    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(outputs, dim=1)

    probabilities = probabilities.squeeze(0).cpu()

    # Convert class indices back into class names
    idx_to_class = {
        index: name
        for name, index in class_to_idx.items()
    }

    predicted_index = probabilities.argmax().item()

    predicted_class = idx_to_class[predicted_index]

    confidence = probabilities[predicted_index].item()

    # Collect probabilities for all classes
    class_probabilities = {}

    for index, probability in enumerate(probabilities):

        class_name = format_class_name(
            idx_to_class[index]
        )

        class_probabilities[class_name] = probability.item()

    # Sort probabilities from highest to lowest
    class_probabilities = dict(
        sorted(
            class_probabilities.items(),
            key=lambda item: item[1],
            reverse=True
        )
    )

    return {
        "predicted_class": predicted_class,
        "disease_name": format_class_name(predicted_class),
        "confidence": confidence,
        "class_probabilities": class_probabilities
    }