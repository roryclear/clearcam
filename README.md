<p align="center">
  <img src="images/logo.png" alt="logo" width="100" />
</p>

# clearcam: Add object detection, tracking, mobile notifications, AI summaries, and search to any security camera.

<table align="center" cellspacing="0" cellpadding="0" style="border-collapse: collapse;">
<tr valign="top">
<td style="padding-right: 10px;">
<img src="images/server.PNG" alt="Server" width="400" /><br/>
<img src="images/det.jpg" alt="detection" width="400" />
</td>
<td>
<img src="images/zone.PNG" alt="Zone" width="400" />
</td>
</tr>

<tr>
  <td colspan="2" align="center" style="padding-top: 12px;">
    <div style="margin-bottom: 8px; font-weight: bold;">
      Search for events with natural language
    </div>
    <img src="images/sonata.PNG" alt="Sonata" style="width:100%; max-width:1000px;" />
  </td>
</tr>
<tr>
  <td colspan="2" align="center" style="padding-top: 12px;">
    <div style="margin-bottom: 8px; font-weight: bold;">
      *New* Search for events by detected text
    </div>
    <img src="images/ocr_search.png" alt="OCR Search" style="width:100%; max-width:1000px;" />
  </td>
</tr>
<tr>
  <td align="center" style="width:60%; padding-right:10px;">
    <img src="images/shenzhen.jpg" alt="Shenzhen" width="100%" style="width:100%; display:block;" />
  </td>
  <td align="center" style="width:40%;">
    <img src="images/jazz_zoom.jpg" alt="Jazz" width="100%" style="width:100%; display:block;" />
  </td>
</tr>
<tr>
  <td colspan="2" align="center" style="padding: 20px 0;">
    <div style="margin-bottom: 8px; font-weight: bold;">
      *NEW* AI Notification Summaries with Qwen3 VL
    </div>
    <img src="images/notif.jpg" alt="Notification" width="400" />
  </td>
</tr>
<tr>
  <td colspan="2" align="center">
    <img src="images/hood.jpg" alt="Hood" width="300" />
  </td>
</tr>

<tr>
<td>
<img src="images/ios_live.PNG" alt="iOS Live" width="400" />
</td>
<td>
<img src="images/ios_events.PNG" alt="iOS Events" width="400" />
</td>
</tr>

<tr>
  <td align="center">
    <img src="images/fiesta_notif.PNG" alt="Fiesta Notification" width="400" />
  </td>
  <td align="center">
    <img src="images/fiesta_clip.PNG" alt="Fiesta Clip" width="400" />
  </td>
</tr>
<tr>
  <td align="center">
    <img src="images/fire_notif.jpg" alt="Fire Notification" width="400" />
  </td>
  <td align="center">
    <img src="images/fire_clip.jpg" alt="Fire Clip" width="400" />
  </td>
</tr>
</table>


### Don't own an RTSP camera yet?
Try it out with this feed: https://webcam.elcat.kg/Too-Ashu_Tunnel_North/index.m3u8 (https://kg.camera)

## (old) video demo:
https://x.com/RoryClear/status/1959249250811785405

## computer requirements
- Mac, Linux, ~~Windows~~ *ffmpeg fix needed
- ffmpeg
- python3.12 or later

## run NVR + inference in python from source
1. pip install -r requirements.txt
2. python3.12 clearcam.py
3. open localhost:8080 in your browser
4. (optional) enter your Clearcam premium userID in the web UI settings (viewable in iOS app settings page) to receive notifications and clips in the Clearcam iOS and Android app.
- use DEV=AMD / DEV=NV python3.12 clearcam.py if your CPU is being used instead of your GPU
- use BEAM=2 python3.12 clearcam.py for extra performance (wait time on first run)

## Add notifications via your browser (**New**) (Beta)
1. Open settings in Clearcam
2. Press Generate Vapid key and copy the generated key
3. Using the device you would like to receive notifications on, open https://roryclear.github.io/selfnotify/subscribe.html, copy the generated Vapid key, and press generate
    - if using an iOS device, you must add the homepage to your home screen to generate the keys.json file
4. Copy the downloaded keys.json file into Clearcam/notify_keys on your computer

## Bring your own notifications!
- You can now change the URL notifications are sent to in settings.
- Use Home Assistant, Pushover, N8N, or any program to send yourself alerts.
- Sample Pushover notification server included: https://github.com/roryclear/clearcam/blob/main/utils/sample_server.py

## install iOS App from source
1. git clone https://github.com/roryclear/clearcam.git
2. open ios/clearcam.xcodeproj

## iOS requirements
- iOS 15 or newer
- iPhone SE (1st gen) or newer (older iPhones *might* work)
- dependencies: NONE!

<table border="0" cellspacing="0" cellpadding="0">
  <tr>
    <td align="center">
      <a href="https://apps.apple.com/gb/app/clearcam/id6743237694">
        <img src="https://developer.apple.com/assets/elements/badges/download-on-the-app-store.svg"
             alt="Download on the App Store"
             height="50"/>
      </a>
    </td>
    <td align="center">
      <a href="https://play.google.com/store/apps/details?id=com.rors.clearcam">
        <img src="https://play.google.com/intl/en_us/badges/static/images/badges/en_badge_web_generic.png"
             alt="Get it on Google Play"
             height="50"/>
      </a>
    </td>
  </tr>
</table>

</br>
<table>
  <tr>
    <td><img src="images/recording.PNG" alt="Screenshot" width="300"/></td>
    <td><img src="images/browser_events.PNG" alt="Screenshot" width="300"/></td>
  </tr>
</table>
<img src="images/browser_playback.PNG" alt="Screenshot"/>

# Signing Up for Clearcam Premium

## Features
- View your live camera feeds remotely.
- Receive notifications on events (objects/people detected).
- View event clips remotely.
- End-to-end encryption on all data.
## How to Sign Up

Visit [clearcam.org](https://www.clearcam.org) to sign up, or upgrade to premium in the iOS app.
