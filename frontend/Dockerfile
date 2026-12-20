# Stage 1: build the Angular production bundle
FROM node:24-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

# Stage 2: serve static files with nginx and reverse-proxy /api to the PHP gateway
FROM nginx:1.27-alpine
ENV BACKEND_URL=http://backend-php:80
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist/*/browser /usr/share/nginx/html
EXPOSE 80
