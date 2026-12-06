/**
 * VideoStore: IndexedDB-backed local storage for session video recordings.
 * Allows persisting large binary video blobs (WebM/MP4) without hitting
 * localStorage's 5MB character quota or transmitting data outside the browser.
 */

const DB_NAME = 'kinelab_motion_media_v1';
const DB_VERSION = 1;
const STORE_NAME = 'session_videos';

export class VideoStore {
  constructor({ useMemoryFallback = false } = {}) {
    // Explicit test/in-memory mode only. A failed browser write is not a save.
    this.useMemoryFallback = useMemoryFallback;
    this.memoryStore = new Map();
    this._dbPromise = null;
  }

  _getDB() {
    if (this.useMemoryFallback || typeof indexedDB === 'undefined') return Promise.resolve(null);
    if (this._dbPromise) return this._dbPromise;

    this._dbPromise = new Promise(resolve => {
      try {
        const req = indexedDB.open(DB_NAME, DB_VERSION);
        req.onupgradeneeded = (e) => {
          const db = e.target.result;
          if (!db.objectStoreNames.contains(STORE_NAME)) {
            db.createObjectStore(STORE_NAME, { keyPath: 'sessionId' });
          }
        };
        req.onsuccess = () => {
          const db = req.result;
          db.onversionchange = () => {
            db.close();
            this._dbPromise = null;
          };
          resolve(db);
        };
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    }).then(db => {
      if (!db) this._dbPromise = null; // allow retry when access is restored
      return db;
    });

    return this._dbPromise;
  }

  async saveVideo(sessionId, blob) {
    if (!sessionId || !blob?.size) return false;

    if (this.useMemoryFallback) {
      this.memoryStore.set(sessionId, blob);
      return true;
    }

    return this._write(store => store.put({
      sessionId,
      blob,
      createdAt: Date.now(),
      mimeType: blob.type,
      size: blob.size,
    }));
  }

  async _write(operation) {
    const db = await this._getDB();
    if (!db) return false;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, 'readwrite');
        tx.oncomplete = () => resolve(true);
        tx.onabort = () => resolve(false);
        operation(tx.objectStore(STORE_NAME));
      } catch {
        resolve(false);
      }
    });
  }

  async getVideo(sessionId) {
    if (!sessionId) return null;

    if (this.useMemoryFallback || this.memoryStore.has(sessionId)) {
      return this.memoryStore.get(sessionId) || null;
    }

    const db = await this._getDB();
    if (!db) return this.memoryStore.get(sessionId) || null;

    return new Promise((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, 'readonly');
        const store = tx.objectStore(STORE_NAME);
        const req = store.get(sessionId);
        req.onsuccess = () => {
          const res = req.result;
          resolve(res ? res.blob : null);
        };
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
  }

  async hasVideo(sessionId) {
    if (!sessionId) return false;
    if (this.useMemoryFallback || this.memoryStore.has(sessionId)) {
      return this.memoryStore.has(sessionId);
    }

    const db = await this._getDB();
    if (!db) return this.memoryStore.has(sessionId);

    return new Promise((resolve) => {
      try {
        const tx = db.transaction(STORE_NAME, 'readonly');
        const store = tx.objectStore(STORE_NAME);
        const req = store.count(sessionId);
        req.onsuccess = () => resolve(req.result > 0);
        req.onerror = () => resolve(false);
      } catch {
        resolve(false);
      }
    });
  }

  async deleteVideo(sessionId) {
    if (!sessionId) return true;
    this.memoryStore.delete(sessionId);
    if (this.useMemoryFallback) return true;
    return this._write(store => store.delete(sessionId));
  }

  async clearAll() {
    this.memoryStore.clear();
    if (this.useMemoryFallback) return true;
    return this._write(store => store.clear());
  }
}

export const defaultVideoStore = new VideoStore();
