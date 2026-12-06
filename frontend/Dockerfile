# Angular development server; /api is proxied to the "backend" Compose service
FROM node:24-alpine
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
EXPOSE 4200
CMD ["npm", "run", "start:docker"]
