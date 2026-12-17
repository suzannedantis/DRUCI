import { useRef, useState } from "react";
import useStore from "../../store";
import { processImage } from "../../api/client";

export default function UploadZone({ onResult }) {
  const { setUploading, setUploadProgress, uploading, uploadProgress } = useStore();
  const [dragOver, setDragOver] = useState(false);
  const [preview, setPreview] = useState(null);
  const inputRef = useRef();

  const handleFile = async (file) => {
    if (!file || !["image/jpeg", "image/png"].includes(file.type)) {
      alert("Please upload a JPEG or PNG image.");
      return;
    }
    setPreview(URL.createObjectURL(file));
    setUploading(true);
    setUploadProgress(0);

    try {
      const { data } = await processImage(file, setUploadProgress);
      onResult(data);
    } catch (err) {
      if (err.response?.status === 401) {
        alert("Your session has expired. Please sign in again.");
      } else {
        alert(err.response?.data?.detail || "Processing failed. Is the backend running?");
      }
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="flex flex-col items-center gap-4">
      <div
        onClick={() => inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => { e.preventDefault(); setDragOver(false); handleFile(e.dataTransfer.files[0]); }}
        className={`w-full max-w-lg h-52 border-2 border-dashed rounded-2xl flex flex-col items-center 
          justify-center cursor-pointer transition-all duration-200
          ${dragOver ? "border-blue-500 bg-blue-50" : "border-gray-300 bg-gray-50 hover:bg-gray-100"}`}
      >
        {preview ? (
          <img src={preview} alt="Preview" className="h-full w-full object-contain rounded-2xl" />
        ) : (
          <>
            <span className="text-4xl mb-2">🌊</span>
            <p className="text-gray-600 font-medium">Drop underwater image here</p>
            <p className="text-gray-400 text-sm">or click to browse · JPEG / PNG</p>
          </>
        )}
        <input ref={inputRef} type="file" accept="image/jpeg,image/png"
          className="hidden" onChange={(e) => handleFile(e.target.files[0])} />
      </div>

      {uploading && (
        <div className="w-full max-w-lg">
          <div className="flex justify-between text-sm text-gray-600 mb-1">
            <span>Processing image...</span>
            <span>{uploadProgress}%</span>
          </div>
          <div className="w-full bg-gray-200 rounded-full h-2">
            <div className="bg-blue-500 h-2 rounded-full transition-all"
              style={{ width: `${uploadProgress}%` }} />
          </div>
        </div>
      )}
    </div>
  );
}