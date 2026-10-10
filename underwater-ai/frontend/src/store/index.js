import { create } from "zustand";

const useStore = create((set) => ({
  // Auth
  token: localStorage.getItem("token") || null,
  user:  localStorage.getItem("user")  || null,
  setAuth: (token, user) => {
    localStorage.setItem("token", token);
    localStorage.setItem("user", user);
    set({ token, user });
  },
  logout: () => {
    localStorage.removeItem("token");
    localStorage.removeItem("user");
    set({ token: null, user: null });
  },

  // Current result
  currentResult: null,
  setCurrentResult: (result) => set({ currentResult: result }),
  clearResult: () => set({ currentResult: null }),

  // Upload state
  uploading: false,
  uploadProgress: 0,
  setUploading: (v) => set({ uploading: v }),
  setUploadProgress: (v) => set({ uploadProgress: v }),

  // History
  history: [],
  setHistory: (history) => set({ history }),
}));

export default useStore;