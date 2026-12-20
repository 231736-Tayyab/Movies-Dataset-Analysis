# PHP 8.3 + Apache (mod_php) serving the API gateway from public/
FROM composer:2 AS vendor
WORKDIR /app
COPY composer.json composer.lock* ./
RUN composer install --no-dev --no-interaction --no-progress --prefer-dist --optimize-autoloader --no-scripts

FROM php:8.3-apache
RUN a2enmod rewrite headers \
 && sed -ri 's!/var/www/html!/var/www/app/public!g' /etc/apache2/sites-available/000-default.conf /etc/apache2/apache2.conf \
 && printf '<Directory /var/www/app/public>\n  FallbackResource /index.php\n  AllowOverride None\n</Directory>\n' > /etc/apache2/conf-enabled/app.conf
WORKDIR /var/www/app
COPY --from=vendor /app/vendor ./vendor
COPY src ./src
COPY public ./public
RUN mkdir -p var && chown -R www-data:www-data var
ENV DB_PATH=/var/www/app/var/app.sqlite \
    ML_SERVICE_URL=http://ml-service:5000
EXPOSE 80
HEALTHCHECK --interval=15s --timeout=5s --retries=10 CMD curl -fs http://localhost/api/auth/me -o /dev/null -w '%{http_code}' | grep -q 401 || exit 1
