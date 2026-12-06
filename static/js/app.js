const photoInput = document.querySelector("#photo");
const preview = document.querySelector("#image-preview");
if (photoInput && preview) {
  photoInput.addEventListener("change", () => {
    const file = photoInput.files?.[0];
    if (!file) return;
    preview.src = URL.createObjectURL(file);
    preview.hidden = false;
    document.querySelector("#upload-title").textContent = file.name;
    document.querySelector("#upload-subtitle").textContent = `${(file.size / (1024 * 1024)).toFixed(1)} MB · ready for your check`;
    photoInput.closest(".dropzone").classList.add("has-image");
  });
}
