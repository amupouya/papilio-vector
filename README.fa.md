<div align="center" dir="rtl">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amupouya/papilio-vector/main/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/amupouya/papilio-vector/main/assets/logo-light.svg" width="540" alt="Papilio Vector">
  </picture>
  <h1>Papilio Vector</h1>
  <p>ابزارهای تایپ‌دار دیتابیس برداری برای برنامه‌های ماژولار پایتون</p>
  <p>
    <a href="https://pypi.org/project/papilio-vector/"><img alt="نسخهٔ منتشرشده در PyPI" src="https://img.shields.io/pypi/v/papilio-vector?color=7351C9"></a>
    <a href="https://github.com/amupouya/papilio-vector/actions/workflows/ci.yml"><img alt="وضعیت CI روی main" src="https://github.com/amupouya/papilio-vector/actions/workflows/ci.yml/badge.svg?branch=main&amp;event=push"></a>
    <a href="https://t.me/papilio_framework"><img alt="کانال تلگرام Papilio" src="https://img.shields.io/badge/Telegram-Papilio-26A5E4?logo=telegram&amp;logoColor=white"></a>
    <a href="CONTRIBUTING.md"><img alt="پایتون ۳.۱۱ تا ۳.۱۴" src="https://img.shields.io/badge/Python-3.11%E2%80%933.14-3776AB?logo=python&amp;logoColor=white"></a>
    <a href="LICENSE"><img alt="مجوز MIT" src="https://img.shields.io/badge/license-MIT-7C3AED"></a>
  </p>
  <p><a href="docs/README.md">مستندات</a> · <a href="https://github.com/amupouya/papilio-vector/releases">انتشارها</a> · <a href="CHANGELOG.md">تغییرات</a> · <a href="README.md">English</a></p>
</div>

هر ماژول جست‌وجو و ذخیره‌سازی بردار را با کالکشن تایپ‌دار خودش انجام می‌دهد.
برنامه کلاینت را یک بار می‌سازد و کالکشن‌ها را مستقیم یا از طریق Dishka به ماژول‌ها
می‌دهد. Papilio Vector مدل embedding انتخاب نمی‌کند و به فریم‌ورک وب وابسته نیست.

| نصب از PyPI | قابلیت‌ها |
| --- | --- |
| `python -m pip install 'papilio-vector[chroma]'` | [Chroma](docs/chroma.md) برای کالکشن محلی یا HTTP، نوشتن رکوردها، واردکردن دسته‌ای و جست‌وجوی dense با فیلتر |
| `python -m pip install 'papilio-vector[qdrant]'` | [Qdrant](docs/qdrant.md) برای pointهای بومی، جست‌وجوی فیلترشده و گروهی، جست‌وجوی ترکیبی و پیمایش صفحه‌ای |

## شروع سریع

هر دو نمونه از بردارهای آماده استفاده می‌کنند و در حافظه اجرا می‌شوند. نمونه‌های
[Chroma](docs/chroma.md) و [جست‌وجوی ترکیبی Qdrant](docs/qdrant.md#named-vectors-and-hybrid-search)
حتی وقتی پیش‌نویس نزدیک‌ترین نتیجه باشد، `install` را چاپ می‌کنند. برای تعریف
کالکشن کنار هر ماژول و تزریق اختیاری، [راهنمای ساختار ماژولار](docs/modules.md) را ببینید.

## دربارهٔ پروژه

متکی بر [Chroma](https://www.trychroma.com/)، [Qdrant](https://qdrant.tech/) و
به‌صورت اختیاری [Dishka](https://github.com/reagento/dishka). روش اجرای تست‌ها
در [راهنمای مشارکت](CONTRIBUTING.md) آمده است.

## مجوز

[MIT](LICENSE)
