# video_square_autoframe.py

Script Python de recadrage automatique au format 1:1 (carré) pour vidéos paysage (`W >= H`).

## Prérequis

- Python >= 3.10
- `ffmpeg` et `ffprobe` dans le `PATH`
- Dépendances Python obligatoires :
  ```bash
  pip install opencv-python numpy scipy
  ```
- Dépendances Python optionnelles (recommandées) :
  ```bash
  pip install mediapipe scenedetect
  ```
  - Sans `mediapipe`, repli automatique sur OpenCV Haar (face + profil).
  - Sans `scenedetect`, repli automatique sur la détection de coupures par histogrammes HSV.

## Emplacement des fichiers

- **Vidéo source (`VIDEO`)** : n'importe quel chemin relatif ou absolu lisible par `ffmpeg`. Doit respecter `W >= H`.
- **Dossier de sortie (`DOSSIER`)** : doit être un **sous-dossier relatif** au répertoire contenant `video_square_autoframe.py`. Les chemins absolus, `~` et `..` sont refusés. Le dossier est créé s'il n'existe pas.
- **Fichiers générés** :
  - `<dossier>/<nom_dossier>_<N>.mp4` : vidéo de sortie, `<N>` incrémenté automatiquement à partir de `1` (sans écrasement).
  - `<dossier>/<nom_dossier>_<N>_report.json` : rapport de cadrage (uniquement avec `--debug`).
- **Fichiers créés à côté du script** :
  - `face_landmarker.task` : modèle MediaPipe téléchargé automatiquement au premier lancement (si `mediapipe` est installé).
  - `.haarcascades/` : cascades OpenCV téléchargées automatiquement si absentes du système (en mode repli OpenCV).
  - `.autoframe_sendcmd_cache.json` : cache du test de support du filtre `sendcmd` par version de `ffmpeg`.

En mode interactif (`DOSSIER` omis), le script liste les sous-dossiers présents dans son propre répertoire (hors dossiers cachés et `venv`, `.venv`, `env`, `.env`, `__pycache__`, `node_modules`).

## Utilisation

```bash
python3 -u video_square_autoframe.py VIDEO [DOSSIER] [OPTIONS]
```

### Arguments et options

| Argument / Option | Description |
| --- | --- |
| `VIDEO` | Chemin vers la vidéo source. |
| `DOSSIER` | Nom du sous-dossier de sortie (relatif au script). Si omis : sélection interactive. |
| `--t1 T1` | Début de l'extrait en minutes décimales (`1.5`) ou horloge (`MM:SS`, `HH:MM:SS`). Défaut : `0`. |
| `--t2 T2` | Fin de l'extrait (même format). Défaut : fin de la vidéo. |
| `--audio-lang LANG` | Index de piste (`0`, `1`...) ou code langue (`fr`, `en`, `ru`, `de`, `es`, `it`). Si omis et plusieurs pistes : sélection interactive. |
| `--no-cropdetect` | Désactive la détection et la suppression des bandes noires. |
| `--no-snap` | Désactive le recalage automatique de `t1`/`t2` sur les coupures de plans. |
| `--debug` | Écrit le rapport JSON `<nom_dossier>_<N>_report.json`. |

### Mode batch

Si `--t1` et `--t2` sont tous deux omis, le script demande les bornes interactivement puis propose d'enchaîner d'autres extraits du même fichier source.

### Exemples

Mode interactif (dossier, piste audio, bornes, mode batch) :
```bash
python3 -u video_square_autoframe.py /chemin/vers/film.mkv
```

Mode non interactif :
```bash
python3 -u video_square_autoframe.py /chemin/vers/film.mkv Extraits_Film --t1 12:30 --t2 13:15 --audio-lang fr
```

Sans suppression des bandes noires ni recalage de bornes :
```bash
python3 -u video_square_autoframe.py clip.mp4 Sortie --t1 0.5 --t2 1.25 --no-cropdetect --no-snap
```

## Fonctionnement

1. **Sondage (`ffprobe`)** : lecture des dimensions, rotation, FPS, durée et pistes audio. Arrêt immédiat si `W < H`.
2. **Recalage des bornes (sauf `--no-snap`)** : détecte les coupures de plans autour de `t1` et `t2`. Supprime un fragment de plan <= `1.5 s`, sinon étend/recule jusqu'à `4.0 s` pour s'aligner sur une coupure franche.
3. **Extraction temporaire** : si `[t1, t2]` est un sous-intervalle, extrait le segment à FPS constant (`libx264` CRF 14, audio `pcm_s16le`) dans un dossier temporaire.
4. **Suppression des bandes noires (sauf `--no-cropdetect`)** : `ffmpeg cropdetect` sur les 5 premières secondes (médiane). La taille du carré `S` vaut la hauteur active arrondie au nombre pair inférieur.
5. **Détection de plans** : `AdaptiveDetector` (`PySceneDetect`) validé par distance de Bhattacharyya sur histogrammes HSV (largeur 320 px), changement de disposition des visages et détection de fondus enchaînés. Fusion des plans < `0.5 s`.
6. **Suivi et cadrage par plan** :
   - Détection de visages échantillonnée à `12 fps` (MediaPipe `FaceLandmarker` ou repli OpenCV Haar) et suivi inter-images (IoU + proximité).
   - Détection d'activité vocale (VAD) sur l'audio mono 16 kHz (seuil : 10e percentile + `6 dB`).
   - Sélection du locuteur actif par activité labiale pondérée par la frontalité (hystérésis `0.40 s`, ratio `1.40`).
   - Mode de cadrage horizontal `x(t)` :
     - `fixe_centre` : aucun visage qualifié.
     - `fixe_ensemble` : amplitude totale de mouvement <= `6 %` de `S`.
     - `suivi_adaptatif` : cadrage groupé si les visages tiennent dans `0.85 * S`, sinon suivi du locuteur actif ; zone morte `4 %` de `S`, vitesse max `3.5 * S/s`, lissage gaussien zéro-phase (`0.18 s`). Coordonnées `x` paires (`yuv420p`).
7. **Encodage et validation** :
   - Rendu en une passe via `ffmpeg` (`sendcmd` + `crop`), ou repli pipe `rawvideo` si `sendcmd` échoue à l'auto-test.
   - Sortie MP4 : H.264 (`libx264`, CRF `18`, preset `medium`, `yuv420p`, `+faststart`), audio AAC `192k`.
   - Validation `ffprobe` (dimensions `SxS`, durée, présence audio) puis renommage atomique depuis `.part`.

## Configuration

Les paramètres internes sont regroupés dans `BLOC CONFIG` en tête de `video_square_autoframe.py` (lignes 46-74) :

- Encodage : `CRF`, `PRESET`, `AUDIO_BITRATE`
- Analyse : `ANALYSIS_FPS`, `ANALYSIS_WIDTH`, `HIST_WIDTH`, `MIN_SHOT_S`
- Recalage des bornes : `SNAP_MAX_TRIM_S`, `SNAP_MAX_EXTEND_S`
- Cadrage et suivi : `FIT_RATIO`, `DEADZONE`, `SMOOTH_SIGMA_S`, `MAX_PAN`, `LOST_HOLD_S`, `DWELL_S`, `SWITCH_RATIO`

## Codes de retour

| Code | Signification |
| --- | --- |
| `0` | Succès |
| `1` | Erreur d'exécution (fichier introuvable, bornes ou piste invalides, échec `ffmpeg`) |
| `2` | Dossier de sortie invalide |
| `3` | `ffmpeg` ou `ffprobe` introuvable dans le `PATH` |
| `4` | Vidéo source en format portrait (`W < H`) |
| `5` | Échec de validation du fichier de sortie |
